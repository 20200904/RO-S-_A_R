"""Stage C of the M3 post-hoc analysis (docs/M3_ERROR_ANALYSIS_PLAN.md): per-frame features from
stages A and B, the nine analysis items, the hypothesis checks fixed in the plan, figures and the
report results/M3_POSTHOC_ANALYSIS.md. Simulated Franka Panda (MuJoCo). POST-HOC: nothing here
changes a model, a threshold or a present rule.

  .venv/bin/python scripts/posthoc_analysis.py [--rebuild-features]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from posthoc_common import (LABELS, MODELS, OUT, POSTHOC_NOTE, RESULTS, ROOT, RUNS, SPLITS, RobotDistance,  # noqa: E402
                            backproject, bootstrap_ci, final_json, largest_cc, provenance, runs_of, unpack, write_json)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage, stats  # noqa: E402

from perception.data import HumanData  # noqa: E402
from sim.human import SEGMENTS, zone_code  # noqa: E402
from sim.scene import build_scene, load_config  # noqa: E402

LUM = np.array([0.2126, 0.7152, 0.0722])
SHIFTS = ("test_shift_scene", "test_shift_camera", "test_shift_depth")
THRESH = (1, 10, 50, 100, 300)


# =================================================================== features (one pass over all frames)
def episode_meta(e: dict, split: str, cam_cfg: dict) -> dict:
    h = e["human"]
    col = h["appearance"]["colours"] if h.get("appearance") else None
    r = {"split": split, "episode": e["id"], "htype": e["human_type"], "domain": e.get("domain")}
    if col:
        r.update(light=h["appearance"]["light_diffuse"], height=h["appearance"]["height"],
                 lum_shirt=float(np.asarray(col["shirt"][:3]) @ LUM), lum_trousers=float(np.asarray(col["trousers"][:3]) @ LUM))
        r["lum_min"] = min(r["lum_shirt"], r["lum_trousers"])
    sh = h.get("shift")
    if sh:
        r["shift"] = sh["kind"]
        if sh["kind"] == "shift_scene":
            b = sh["boxes"]
            edges = [2 * x for bb in b for x in bb["half"]]
            pos = np.asarray(h["true_cam_pos"])
            R = _cam_R(h["true_cam_quat"])
            f = 0.5 * cam_cfg["height"] / np.tan(np.deg2rad(cam_cfg["fovy_deg"]) / 2)
            c = np.array([b[0]["xy"][0], b[0]["xy"][1], b[0]["half"][2]])
            p = R.T @ (c - pos)
            import colorsys
            rgb = b[0]["rgba"][:3]
            r.update(n_boxes=len(b), box_edge_max=max(edges), box_edge_mean=float(np.mean(edges)),
                     box_lum=float(np.asarray(rgb) @ LUM), box_hue=colorsys.rgb_to_hsv(*rgb)[0],
                     box_dist_cam=float(min(np.linalg.norm(np.array([x["xy"][0], x["xy"][1], x["half"][2]]) - pos) for x in b)),
                     box_u=float(f * p[0] / -p[2] + cam_cfg["width"] / 2), box_v=float(-f * p[1] / -p[2] + cam_cfg["height"] / 2))
        elif sh["kind"] == "shift_camera":
            r.update(rot_deg=sh["rot_deg"], trans_m=float(np.linalg.norm(sh["trans"])))
        elif sh["kind"] == "shift_depth":
            r.update(noise_k=sh["noise_k"], dropout_prob=sh["dropout_prob"])
    return r


def _cam_R(quat):
    from posthoc_common import cam_rotation
    return cam_rotation(quat)


def build_features() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from perception.p0_depth import P0Renderer
    from scripts.eval_p0 import calibrated_pose
    hd = HumanData(load_config("perception.yaml"))
    h = dict(hd.manifest["configs"]["human"])
    h["enabled"] = True
    cam_cfg, zones = h["safety_camera"], h["zones"]
    R = P0Renderer(build_scene(human_cfg=h), cam_cfg)
    rdist = RobotDistance(build_scene(human_cfg=h))
    seg_names = list(SEGMENTS)
    near = np.ones((7, 7), bool)
    present_px = {m: final_json(m)["present_px"] for m in MODELS}
    frames, gts, metas = [], [], []
    t0 = time.time()
    for split in SPLITS:
        dumps = {m: np.load(RUNS / m / f"{split}.npz") for m in MODELS}
        labs = np.load(RUNS / "labels" / f"{split}.npz")
        eps = hd.episodes(split)
        for i, e in enumerate(eps):
            metas.append(episode_meta(e, split, cam_cfg))
            f = hd.load_frames(e["id"], ("depth", "mask", "gt_zone", "gt_sep_min", "row"))
            pq = pd.read_parquet(hd.path(e["id"], ".parquet"),
                                 columns=[f"q_reported_{j}" for j in range(7)] + ["gt_nearest_segment"]).to_numpy()[f["row"]]
            q, segs = pq[:, :7], pq[:, 7].astype(int)
            gt = f["mask"].astype(bool)
            depth = f["depth"].astype(np.float32)
            L = labs[f"l_{e['id']}"]
            pos, quat = calibrated_pose(e)
            R.set_camera(pos, quat)
            bg = R.background()
            dz = np.zeros_like(bg, bool)
            dz[:, 1:] |= np.abs(np.diff(bg, axis=1)) > 0.05
            dz[:, :-1] |= np.abs(np.diff(bg, axis=1)) > 0.05
            dz[1:, :] |= np.abs(np.diff(bg, axis=0)) > 0.05
            dz[:-1, :] |= np.abs(np.diff(bg, axis=0)) > 0.05
            near_edge = ndimage.distance_transform_edt(~dz) <= 3
            masks = {m: unpack(dumps[m][f"m_{e['id']}"], gt.shape[1:]) for m in MODELS}
            for k in range(len(gt)):
                rdist.set_q(q[k])
                rd = R.robot(q[k])
                from scipy.spatial import cKDTree
                rpts = backproject(rd, rd > 0, pos, quat, cam_cfg["fovy_deg"])
                vis_tree = cKDTree(rpts) if len(rpts) else None

                def est(sel):
                    pts = backproject(depth[k], sel, pos, quat, cam_cfg["fovy_deg"])
                    full = rdist.min_distance(pts)
                    vis = float(vis_tree.query(pts)[0].min()) if (len(pts) and vis_tree is not None) else float("inf")
                    return full, vis, len(pts)
                g = gt[k]
                robot_near = ndimage.binary_dilation(L[k] == LABELS.index("robot"), structure=near)
                fo, vo, _ = est(g)
                gts.append({"split": split, "episode": e["id"], "frame": k, "htype": e["human_type"],
                            "zone": int(f["gt_zone"][k]), "gt_px": int(g.sum()), "gt_sep": float(f["gt_sep_min"][k]),
                            "nearest_segment": seg_names[segs[k]] if segs[k] >= 0 else None,
                            "touches_border": bool(g[0].any() or g[-1].any() or g[:, 0].any() or g[:, -1].any()),
                            "near_robot_frac": float((g & robot_near).sum() / g.sum()) if g.any() else np.nan,
                            "est_full_gt": fo, "est_vis_gt": vo})
                for m in MODELS:
                    pm = masks[m][k]
                    fp = pm & ~g
                    lcc, ncc = largest_cc(pm)
                    cls = np.bincount(L[k][fp], minlength=len(LABELS))
                    fu, vi, npts = est(pm)
                    row = {"split": split, "episode": e["id"], "frame": k, "model": m, "pred_px": int(pm.sum()),
                           "present": bool(pm.sum() >= present_px[m]), "inter": int((pm & g).sum()),
                           "union": int((pm | g).sum()), "lcc": lcc, "ncc": ncc, "fp_px": int(fp.sum()),
                           "fp_near_edge": int((fp & near_edge).sum()), "est_full": fu, "est_vis": vi, "est_points": npts}
                    row.update({f"fp_{c}": int(cls[j]) for j, c in enumerate(LABELS)})
                    frames.append(row)
            if (i + 1) % 10 == 0:
                print(f"  features {split}: {i + 1}/{len(eps)} episodes ({time.time() - t0:.0f} s)", flush=True)
    R.close()
    ft, gt_t, ep = pd.DataFrame(frames), pd.DataFrame(gts), pd.DataFrame(metas)
    ft = ft.merge(gt_t, on=["split", "episode", "frame"], how="left")
    zc = lambda s: s.map(lambda x: zone_code(x, zones) if np.isfinite(x) else 0)
    ft["est_zone"] = zc(ft["est_full"])
    ft["est_zone_vis"] = zc(ft["est_vis"])
    gt_t["est_zone_gt"] = zc(gt_t["est_full_gt"])
    gt_t["est_zone_vis_gt"] = zc(gt_t["est_vis_gt"])
    return ft, gt_t, ep


# =================================================================== helpers
def H(hid: str, statement: str, held, value) -> dict:
    return {"id": hid, "statement": statement, "held": None if held is None else bool(held), "value": value}


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return None
    return float(stats.spearmanr(x[ok], y[ok]).statistic)


def shares(df: pd.DataFrame) -> dict:
    tot = df["fp_px"].sum()
    return {c: (float(df[f"fp_{c}"].sum() / tot) if tot else None) for c in LABELS} | {"fp_pixels": int(tot)}


def per_episode_rates(df: pd.DataFrame) -> pd.DataFrame:
    neg = df[df.gt_px == 0]
    g = neg.groupby("episode")
    out = pd.DataFrame({"frames_no_person": g.size(), "fpr": g["present"].mean(), "fp_px_mean": g["fp_px"].mean()})
    pos = df[df.gt_px > 0].groupby("episode")
    out = out.join(pd.DataFrame({"person_iou": pos["inter"].sum() / pos["union"].sum().clip(lower=1)}), how="outer")
    return out.reset_index()


def missed_ss(df):
    return (df.zone >= 1) & ~df.present


# =================================================================== items
def item1(ft, ep):
    d = ft[(ft.split == "test_shift_scene")]
    out = {"fp_class_shares_no_person_frames": {}, "per_episode": {}, "correlations": {}}
    hyp = []
    e = ep[ep.split == "test_shift_scene"].set_index("episode")
    for m in MODELS:
        dm = d[d.model == m]
        out["fp_class_shares_no_person_frames"][m] = shares(dm[dm.gt_px == 0])
        pe = per_episode_rates(dm).set_index("episode").join(e[["box_edge_max", "box_lum", "box_hue", "box_dist_cam", "box_u", "box_v"]])
        out["per_episode"][m] = pe.reset_index().replace({np.nan: None}).to_dict("records")
        pe = pe[pe.frames_no_person > 0]
        out["correlations"][m] = {f"fp_px_mean~{c}": rho(pe[c], pe["fp_px_mean"]) for c in
                                  ("box_edge_max", "box_lum", "box_hue", "box_dist_cam", "box_u", "box_v")} | \
                                 {f"fpr~{c}": rho(pe[c], pe["fpr"]) for c in ("box_edge_max", "box_lum", "box_dist_cam")}
    s = {m: out["fp_class_shares_no_person_frames"][m]["box"] for m in MODELS}
    hyp.append(H("H1a", ">= 80% of FP pixels (no-person frames) on the boxes for P0, P1, P1_jitter",
                 all(s[m] is not None and s[m] >= 0.8 for m in ("P0", "P1", "P1_jitter")), {m: s[m] for m in MODELS}))
    frac = {}
    for m in ("P0", "P1", "P1_jitter"):
        pe = pd.DataFrame(out["per_episode"][m])
        pe = pe[pe.frames_no_person.fillna(0) > 0]
        frac[m] = float((pe.fpr >= 0.9).mean())
    hyp.append(H("H1b", "per-episode FPR >= 0.9 in >= 90% of episodes with no-person frames (P0, P1, P1_jitter)",
                 all(v >= 0.9 for v in frac.values()), frac))
    p3 = s["P3"]
    hyp.append(H("H1c", "P3 has < 1% of FP pixels on the boxes", (p3 is None) or p3 < 0.01, p3))
    return out, hyp


def item2(ft):
    out = {}
    for (m, sp), d in ft.groupby(["model", "split"]):
        neg, pos = d.gt_px == 0, d.gt_px > 0
        for rule, col in (("total_px", "pred_px"), ("largest_cc", "lcc")):
            for n in THRESH:
                pr = d[col] >= n
                out.setdefault(m, {}).setdefault(sp, {}).setdefault(rule, {})[str(n)] = {
                    "fpr": float(pr[neg].mean()) if neg.any() else None, "present_recall": float(pr[pos].mean()) if pos.any() else None,
                    "false_present_frames": int((pr & neg).sum()), "missed_slow_or_stop": int(((d.zone >= 1) & ~pr).sum())}
    v = {sp: {r: out["P0"][sp][r]["100"]["fpr"] for r in ("total_px", "largest_cc")} for sp in SHIFTS}
    hyp = [H("H2a", "at 100 px (either rule) P0's FPR stays > 0.5 on all three shift splits",
             all(x > 0.5 for d_ in v.values() for x in d_.values()), v)]
    base = out["P1"]["test_hard"]["total_px"]["1"]["false_present_frames"]
    left = out["P1"]["test_hard"]["largest_cc"]["50"]["false_present_frames"]
    hyp.append(H("H2b", "on test_hard a 50 px largest-component rule removes >= 80% of P1's false-present frames",
                 base > 0 and (1 - left / base) >= 0.8, {"baseline_frames": base, "remaining_frames": left}))
    strict = {}
    for m in ("P0", "P1"):
        strict[m] = [(sp, n) for sp in SPLITS for n in ("10", "50", "100")
                     if out[m][sp]["largest_cc"][n]["fpr"] is not None and
                     out[m][sp]["largest_cc"][n]["fpr"] < out[m][sp]["total_px"][n]["fpr"]]
    hyp.append(H("H2c", "largest-component rule strictly lower FPR than total-pixel rule at 10-100 px on >= 1 split, for P0 and for P1",
                 all(len(v) > 0 for v in strict.values()), {k: [f"{a}@{b}" for a, b in v] for k, v in strict.items()}))
    return out, hyp


def item3(ft, ep):
    d = ft[(ft.split == "test_shift_camera") & (ft.model == "P0")]
    e = ep[ep.split == "test_shift_camera"].set_index("episode")
    pe = d.groupby("episode").agg(fp_px_mean=("fp_px", "mean")).join(e[["rot_deg", "trans_m"]])
    ra, rt = rho(pe.rot_deg, pe.fp_px_mean), rho(pe.trans_m, pe.fp_px_mean)
    edge = float(d.fp_near_edge.sum() / max(d.fp_px.sum(), 1))
    out = {"per_episode": pe.reset_index().to_dict("records"), "rho_angle": ra, "rho_translation": rt,
           "fp_class_shares": shares(d), "fp_share_within_3px_of_background_depth_edge": edge}
    hyp = [H("H3a", "Spearman rho(bump angle, mean FP area) >= 0.5", None if ra is None else ra >= 0.5, ra),
           H("H3b", "rho with translation < rho with angle", None if (ra is None or rt is None) else rt < ra, {"angle": ra, "translation": rt}),
           H("H3c", "> 50% of FP pixels within 3 px of a background depth edge", edge > 0.5, edge)]
    return out, hyp


def item4(ft, ep):
    d = ft[(ft.split == "test_shift_depth") & (ft.model == "P0")]
    e = ep[ep.split == "test_shift_depth"].set_index("episode")
    pe = per_episode_rates(d).set_index("episode").join(e[["noise_k", "dropout_prob", "lum_min"]])
    neg = pe[pe.frames_no_person.fillna(0) > 0]
    rn, rd = rho(neg.noise_k, neg.fp_px_mean), rho(neg.dropout_prob, neg.fp_px_mean)
    pos = pe[pe.person_iou.notna()]
    rl = rho(pos.lum_min, pos.person_iou)
    out = {"per_episode": pe.reset_index().replace({np.nan: None}).to_dict("records"),
           "rho_noise_fp": rn, "rho_dropout_fp": rd, "rho_lum_person_iou": rl,
           "rho_noise_fpr": rho(neg.noise_k, neg.fpr), "rho_dropout_fpr": rho(neg.dropout_prob, neg.fpr)}
    hyp = [H("H4a", "P0 FPR = 1.0 in every episode with no-person frames", bool((neg.fpr == 1.0).all()),
             {"episodes": int(len(neg)), "min_fpr": float(neg.fpr.min())}),
           H("H4b", "rho(noise, FP area) >= 0.5 and > rho(dropout, FP area)",
             None if rn is None else (rn >= 0.5 and (rd is None or rn > rd)), {"noise": rn, "dropout": rd}),
           H("H4c", "rho(darkest garment luminance, P0 person IoU) >= 0.3", None if rl is None else rl >= 0.3, rl)]
    return out, hyp


def replay_silhouettes(e: dict, man: dict) -> dict:
    """Full in-image silhouette pixels per frame from a deterministic replay (no model)."""
    import mujoco
    from data.build_human_dataset import domain_configs
    from sim.episode import EpisodeStepper
    from sim.sensors.safety_camera import SafetyCamera
    cfgs = domain_configs(man["configs"]["human"], man["configs"]["human_dataset"])
    calib = json.loads((ROOT / "data" / "manifest.json").read_text())["calibration"]
    sc = build_scene(human_cfg=cfgs["main"])
    sc.human.cfg = cfgs[e["domain"]]
    cam = SafetyCamera(sc.model, cfgs["main"]["safety_camera"], sc.human.geom_ids)
    r = mujoco.Renderer(sc.model, cam.cfg["height"], cam.cfg["width"])
    r.enable_segmentation_rendering()
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[4] = 1
    human = np.zeros(sc.model.ngeom, bool)
    human[np.asarray(sc.human.geom_ids, int)] = True
    st = EpisodeStepper(sc, calib, man["seed"], e["index"], None, human_type=e["human_type"], safety_camera=cam)
    full, vis = [], []
    try:
        while not st.done:
            n = len(st.safety)
            st.step()
            if len(st.safety) > n:
                r.update_scene(st.rig.d, camera="safety_cam", scene_option=opt)
                seg = r.render()
                ok = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] >= 0)
                full.append(int(human[seg[..., 0][ok]].sum()))
                vis.append(st.safety[-1].mask.copy())
    finally:
        st.close()
        r.close()
    return {"full_px": full, "visible_masks": vis}


def item5(ft, hd):
    out, hyp = {}, []
    d0 = ft[(ft.split == "test_hard") & (ft.model == "P0")]
    miss = d0[(d0.zone == 2) & (d0.gt_px > 0) & ~d0.present].copy()
    det = d0[(d0.zone == 2) & (d0.gt_px > 0) & d0.present]
    occl = {}
    for eid in sorted(miss.episode.unique()):
        e = hd.by_id[eid]
        rp = replay_silhouettes(e, hd.manifest)
        f = hd.load_frames(eid)
        match = all(np.array_equal(a, b.astype(bool)) for a, b in zip(rp["visible_masks"], f["mask"]))
        occl[eid] = {"replay_masks_match_dataset": bool(match), "full_px": rp["full_px"]}
    miss["full_silhouette_px"] = [occl[r.episode]["full_px"][r.frame] for r in miss.itertuples()]
    miss["occlusion"] = 1 - miss.gt_px / miss.full_silhouette_px.clip(lower=1)
    runs = {eid: runs_of(((d0.episode == eid) & (d0.zone == 2) & (d0.gt_px > 0) & ~d0.present)[d0.episode == eid].to_numpy())
            for eid in miss.episode.unique()}
    cols = ["episode", "frame", "htype", "gt_px", "gt_sep", "nearest_segment", "near_robot_frac", "full_silhouette_px",
            "occlusion", "pred_px", "lcc", "touches_border"]
    meta = {eid: {k: hd.by_id[eid]["human"]["appearance"][k] for k in ("height", "light_diffuse")} for eid in miss.episode.unique()}
    out["5a"] = {"missed_stop_frames": int(len(miss)), "episodes": sorted(miss.episode.unique().tolist()),
                 "run_lengths": runs, "replay": {k: {"replay_masks_match_dataset": v["replay_masks_match_dataset"]} for k, v in occl.items()},
                 "frames": miss[cols].replace({np.nan: None}).to_dict("records"), "appearance": meta,
                 "near_robot_frac_median_missed": float(miss.near_robot_frac.median()) if len(miss) else None,
                 "near_robot_frac_median_detected_stop": float(det.near_robot_frac.median()) if len(det) else None,
                 "occlusion_median_missed": float(miss.occlusion.median()) if len(miss) else None}
    hyp.append(H("H5a-i", "P0's missed stop frames on test_hard come from <= 3 episodes", miss.episode.nunique() <= 3,
                 int(miss.episode.nunique())))
    a, b = out["5a"]["near_robot_frac_median_missed"], out["5a"]["near_robot_frac_median_detected_stop"]
    hyp.append(H("H5a-ii", "median near-robot share in missed frames >= 0.5 and higher than in detected stop frames",
                 None if a is None else (a >= 0.5 and (b is None or a > b)), {"missed": a, "detected": b}))
    d1 = ft[(ft.split == "test_hard") & (ft.model == "P1")]
    fpf = d1[(d1.gt_px == 0) & d1.present]
    light = {eid: hd.by_id[eid]["human"]["appearance"]["light_diffuse"] for eid in d1.episode.unique()
             if hd.by_id[eid]["human"].get("appearance")}
    med = float(np.median(list(light.values())))
    low = float(fpf.episode.map(lambda x: light.get(x, np.nan) < med).mean()) if len(fpf) else None
    out["5b"] = {"false_present_frames": int(len(fpf)), "per_episode": fpf.groupby("episode").size().to_dict(),
                 "per_htype": fpf.groupby("htype").size().to_dict(),
                 "run_lengths": {eid: runs_of(((d1.episode == eid) & (d1.gt_px == 0) & d1.present)[d1.episode == eid].to_numpy())
                                 for eid in fpf.episode.unique()},
                 "fp_class_shares": shares(fpf), "largest_cc_px": fpf.lcc.describe().to_dict(), "components": fpf.ncc.describe().to_dict(),
                 "light_median_test_hard": med, "share_frames_from_below_median_light": low,
                 "light_of_fp_episodes": {k: light.get(k) for k in fpf.episode.unique()}}
    r = out["5b"]["fp_class_shares"]["robot"]
    hyp.append(H("H5b-i", ">= 50% of P1's FP pixels in these frames on the robot", r is not None and r >= 0.5, r))
    hyp.append(H("H5b-ii", ">= 70% of the frames from episodes below the median test_hard light", low is not None and low >= 0.7, low))
    return out, hyp


def item6(ft):
    out = {}
    for (m, sp), d in ft.groupby(["model", "split"]):
        mr, fr = [], []
        for _, de in d.sort_values("frame").groupby("episode"):
            mr += runs_of(missed_ss(de).to_numpy())
            fr += runs_of(((de.gt_px == 0) & de.present).to_numpy())
        out.setdefault(m, {})[sp] = {
            "longest_missed_slow_or_stop_frames": max(mr, default=0), "longest_missed_s": max(mr, default=0) / 10,
            "longest_false_present_frames": max(fr, default=0), "longest_false_present_s": max(fr, default=0) / 10,
            "missed_run_lengths_hist": dict(zip(*np.unique(mr, return_counts=True))) if mr else {},
            "false_present_run_lengths_hist": dict(zip(*np.unique(fr, return_counts=True))) if fr else {}}
        for k in ("missed_run_lengths_hist", "false_present_run_lengths_hist"):
            out[m][sp][k] = {str(int(a)): int(b) for a, b in out[m][sp][k].items()}
    t = {m: out[m]["test"]["longest_missed_slow_or_stop_frames"] for m in ("P0", "P1", "P1_jitter")}
    hyp = [H("H6a", "no missed slow-or-stop run > 5 frames on test (P0, P1, P1_jitter)", all(v <= 5 for v in t.values()), t)]
    s = {sp: out["P0"][sp]["longest_false_present_frames"] for sp in SHIFTS}
    hyp.append(H("H6b", "P0's longest false-present run >= 20 frames on every shift split", all(v >= 20 for v in s.values()), s))
    p = {sp: out["P3"][sp]["longest_missed_slow_or_stop_frames"] for sp in SPLITS}
    hyp.append(H("H6c", "P3's longest missed slow-or-stop run >= 10 frames on every split", all(v >= 10 for v in p.values()), p))
    return out, hyp


def loc_stats(est, gt, zone, est_zone) -> dict:
    est, gt = np.asarray(est, float), np.asarray(gt, float)
    ok = np.isfinite(est) & np.isfinite(gt)
    err = est[ok] - gt[ok]
    cm = np.zeros((3, 3), int)
    np.add.at(cm, (np.asarray(zone, int), np.asarray(est_zone, int)), 1)
    stop = cm[2]
    return {"frames_both_finite": int(ok.sum()),
            "error_median_m": float(np.median(err)) if len(err) else None, "error_mean_m": float(np.mean(err)) if len(err) else None,
            "abs_error_median_m": float(np.median(np.abs(err))) if len(err) else None,
            "error_p10_m": float(np.percentile(err, 10)) if len(err) else None, "error_p90_m": float(np.percentile(err, 90)) if len(err) else None,
            "share_estimate_ge_truth": float((err >= 0).mean()) if len(err) else None,
            "confusion_rows_true_cols_est_safe_slow_stop": cm.tolist(), "zone_accuracy": float(np.trace(cm) / cm.sum()),
            "true_stop_estimated_as": {"safe": int(stop[0]), "slow": int(stop[1]), "stop": int(stop[2])}}


def item7(ft, gt_t):
    out = {"method": ("person side: predicted mask pixels with valid depth, back-projected with the calibrated camera "
                      "(visible surface only); robot side: all collision geoms (link convex hulls, base, peg) at the reported "
                      "joints, exact point-to-geom distance (mj_geomDistance) refined from k-d tree candidates; no predicted "
                      "pixel -> safe. Secondary: robot side = robot's visible depth surface."),
           "bias": ("Approximate: the person's hidden side, mixed edge pixels and depth dropout are not modelled; false-positive "
                    "pixels count as person; the camera-shift split uses the (wrong) calibrated pose. The visible-surface robot "
                    "version can only overestimate the distance to the robot."), "full_geometry": {}, "visible_surface": {}}
    for sp in SPLITS:
        g = gt_t[gt_t.split == sp]
        out["full_geometry"].setdefault("GT_mask_oracle", {})[sp] = loc_stats(g.est_full_gt, g.gt_sep, g.zone, g.est_zone_gt)
        out["visible_surface"].setdefault("GT_mask_oracle", {})[sp] = loc_stats(g.est_vis_gt, g.gt_sep, g.zone, g.est_zone_vis_gt)
        for m in MODELS:
            d = ft[(ft.split == sp) & (ft.model == m)]
            out["full_geometry"].setdefault(m, {})[sp] = loc_stats(d.est_full, d.gt_sep, d.zone, d.est_zone)
            out["visible_surface"].setdefault(m, {})[sp] = loc_stats(d.est_vis, d.gt_sep, d.zone, d.est_zone_vis)
    o = out["full_geometry"]["GT_mask_oracle"]["test"]["error_median_m"]
    hyp = [H("H7a", "GT-mask + full geometry: median error on test in [0, +0.05] m", o is not None and 0 <= o <= 0.05, o)]
    v = {}
    for m in ("P0", "P1"):
        s = out["full_geometry"][m]["test"]
        st = s["true_stop_estimated_as"]
        v[m] = {"zone_accuracy": s["zone_accuracy"], "true_stop_estimated_as": st}
    ok = all(v[m]["zone_accuracy"] >= 0.9 and v[m]["true_stop_estimated_as"]["slow"] >= v[m]["true_stop_estimated_as"]["safe"]
             and (v[m]["true_stop_estimated_as"]["slow"] + v[m]["true_stop_estimated_as"]["safe"]) > 0 for m in v)
    hyp.append(H("H7b", "P0 and P1 on test: zone accuracy >= 0.90 and the most common true-stop error is 'slow'", ok, v))
    c = {m: (out["visible_surface"][m]["test"]["error_median_m"], out["full_geometry"][m]["test"]["error_median_m"]) for m in MODELS}
    hyp.append(H("H7c", "visible-surface median error > full-geometry median error for every model on test",
                 all(a is not None and b is not None and a > b for a, b in c.values()),
                 {m: {"visible": a, "full": b} for m, (a, b) in c.items()}))
    return out, hyp


def episode_sums(d: pd.DataFrame, episodes) -> dict:
    d = d.assign(pos=d.gt_px > 0, neg=d.gt_px == 0)
    d = d.assign(tp=d.present & d.pos, fn=~d.present & d.pos, fp=d.present & d.neg,
                 slow_n=d.pos & (d.zone == 1), stop_n=d.pos & (d.zone == 2))
    d = d.assign(slow_tp=d.slow_n & d.present, stop_tp=d.stop_n & d.present, mss=missed_ss(d))
    g = d.groupby("episode")[["inter", "union", "tp", "fn", "fp", "neg", "slow_n", "slow_tp", "stop_n", "stop_tp", "mss"]].sum()
    g = g.reindex(episodes)
    return {k: g[k].to_numpy(float) for k in g.columns}


STATS = {"pooled_iou": lambda s: s["inter"] / max(s["union"], 1),
         "present_recall": lambda s: s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else np.nan,
         "fpr": lambda s: s["fp"] / s["neg"] if s["neg"] else np.nan,
         "recall_slow": lambda s: s["slow_tp"] / s["slow_n"] if s["slow_n"] else np.nan,
         "recall_stop": lambda s: s["stop_tp"] / s["stop_n"] if s["stop_n"] else np.nan,
         "missed_slow_or_stop": lambda s: s["mss"]}


def item8(ft, n_boot=2000):
    out, paired = {}, {}
    for sp in SPLITS:
        d = ft[ft.split == sp]
        eps = sorted(d.episode.unique())
        idx = np.random.default_rng(0).integers(0, len(eps), size=(n_boot, len(eps)))
        sums = {m: episode_sums(d[d.model == m], eps) for m in MODELS}
        for m in MODELS:
            out.setdefault(m, {})[sp] = {k: bootstrap_ci(sums[m], f, idx=idx) for k, f in STATS.items()}
        paired[sp] = {}
        for k, f in STATS.items():
            a = np.array([f({q: v[i].sum() for q, v in sums["P1"].items()}) for i in idx], float)
            b = np.array([f({q: v[i].sum() for q, v in sums["P1_jitter"].items()}) for i in idx], float)
            dlt = (a - b)[np.isfinite(a - b)]
            pt = f({q: v.sum() for q, v in sums["P1"].items()}) - f({q: v.sum() for q, v in sums["P1_jitter"].items()})
            paired[sp][k] = {"point": float(pt), "lo": float(np.percentile(dlt, 2.5)) if len(dlt) else None,
                             "hi": float(np.percentile(dlt, 97.5)) if len(dlt) else None}
    o = {"ci95": out, "paired_P1_minus_P1_jitter": paired, "episodes_resampled_within_split": True, "n_boot": n_boot, "seed": 0}
    a, b, c = paired["test"]["pooled_iou"], paired["test_hard"]["fpr"], paired["test_shift_scene"]["fpr"]
    hyp = [H("H8a", "test: paired P1 - P1_jitter pooled-IoU interval above 0", a["lo"] is not None and a["lo"] > 0, a),
           H("H8b", "test_hard: paired P1 - P1_jitter FPR interval above 0", b["lo"] is not None and b["lo"] > 0, b),
           H("H8c", "test_shift_scene: paired FPR interval includes 0", c["lo"] is not None and c["lo"] <= 0 <= c["hi"], c)]
    return o, hyp


def item9(ft, ep):
    d = ft[ft.model == "P3"]
    out = {"fp_class_shares_all_splits": shares(d), "fp_class_shares_per_split": {sp: shares(d[d.split == sp]) for sp in SPLITS}}
    t = d[(d.split == "test") & (d.gt_px > 0)].copy()
    t["miss"] = ~t.present
    b = t.groupby("touches_border")["miss"].mean().to_dict()
    q = pd.qcut(t.gt_px.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])     # rank-based: ties split evenly
    bq = t.groupby(q, observed=True)["miss"].mean().to_dict()
    e = ep[ep.split == "test"].set_index("episode")
    t = t.join(e[["lum_min"]], on="episode")
    out.update({"test_miss_rate_by_border": {str(k): float(v) for k, v in b.items()},
                "test_miss_rate_by_visible_px_quartile": {str(k): float(v) for k, v in bq.items()},
                "test_visible_px_quartile_edges": [float(x) for x in np.percentile(t.gt_px, [0, 25, 50, 75, 100])],
                "test_miss_rate_by_htype": t.groupby("htype")["miss"].mean().to_dict(),
                "test_miss_rate_by_zone": {str(k): float(v) for k, v in t.groupby("zone")["miss"].mean().items()},
                "test_rho_lum_miss": rho(t.lum_min, t.miss.astype(float)),
                "test_rho_gt_sep_miss": rho(t.gt_sep, t.miss.astype(float))})
    r = out["fp_class_shares_all_splits"]["robot"]
    hb = (b.get(True), b.get(False))
    hq = (bq.get("Q1"), bq.get("Q4"))
    hyp = [H("H9a", ">= 80% of P3's FP pixels (all splits) on the robot", r is not None and r >= 0.8, r),
           H("H9b", "P3 miss rate (test) at the image border >= 2x away from it",
             None if None in hb else (hb[1] == 0 and hb[0] > 0) or (hb[1] > 0 and hb[0] / hb[1] >= 2), {"border": hb[0], "not_border": hb[1]}),
           H("H9c", "P3 miss rate (test) lowest visible-pixel quartile >= 3x highest quartile",
             None if None in hq else (hq[1] == 0 and hq[0] > 0) or (hq[1] > 0 and hq[0] / hq[1] >= 3), {"Q1": hq[0], "Q4": hq[1]})]
    return out, hyp


# =================================================================== figures and report
def figures(ft, ep, gt_t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = []
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    e = ep.set_index("episode")
    for a, m in zip(ax, ("P0", "P1", "P1_jitter")):
        d = ft[(ft.split == "test_shift_scene") & (ft.model == m) & (ft.gt_px == 0)]
        pe = d.groupby("episode").fp_px.mean().to_frame().join(e.box_edge_max)
        a.scatter(pe.box_edge_max, pe.fp_px, s=12)
        a.set(title=f"{m}", xlabel="largest box edge (m)", ylabel="mean FP px / frame (no person)")
    fig.suptitle("Post-hoc: test_shift_scene, false-positive area vs box size")
    fig.tight_layout()
    figs.append(("posthoc_scene_box_size.png", fig))
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    d = ft[(ft.split == "test_shift_camera") & (ft.model == "P0")]
    pe = d.groupby("episode").fp_px.mean().to_frame().join(e.rot_deg)
    ax.scatter(pe.rot_deg, pe.fp_px, s=12)
    ax.set(xlabel="camera bump (deg)", ylabel="mean FP px / frame", title="Post-hoc: P0, test_shift_camera")
    fig.tight_layout()
    figs.append(("posthoc_camera_angle.png", fig))
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    d = ft[(ft.split == "test_shift_depth") & (ft.model == "P0")]
    pe = d.groupby("episode").fp_px.mean().to_frame().join(e.noise_k)
    ax.scatter(pe.noise_k, pe.fp_px, s=12)
    ax.set(xlabel="depth noise k", ylabel="mean FP px / frame", title="Post-hoc: P0, test_shift_depth")
    fig.tight_layout()
    figs.append(("posthoc_depth_noise.png", fig))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    g = gt_t[(gt_t.split == "test") & np.isfinite(gt_t.gt_sep) & np.isfinite(gt_t.est_full_gt)]
    ax[0].scatter(g.gt_sep, g.est_full_gt, s=2, alpha=0.4)
    d = ft[(ft.split == "test") & (ft.model == "P1") & np.isfinite(ft.gt_sep) & np.isfinite(ft.est_full)]
    ax[1].scatter(d.gt_sep, d.est_full, s=2, alpha=0.4)
    for a, t in zip(ax, ("GT mask (oracle)", "P1")):
        lim = [0, 3]
        a.plot(lim, lim, "k--", lw=0.8)
        for z in (0.5, 1.0):
            a.axvline(z, color="grey", lw=0.5)
            a.axhline(z, color="grey", lw=0.5)
        a.set(xlim=lim, ylim=lim, xlabel="gt_sep_min (m)", ylabel="estimated (m)", title=t)
    fig.suptitle("Post-hoc: estimated vs true person-robot distance, test")
    fig.tight_layout()
    figs.append(("posthoc_localisation_test.png", fig))
    for name, fig in figs:
        fig.savefig(OUT / name, dpi=110)
        plt.close(fig)
    return [n for n, _ in figs]


def f3(x):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f"{x:.3f}" if isinstance(x, float) else str(x))


def report(prov, items, hyps, figs) -> str:
    L = ["<!-- generated by scripts/posthoc_analysis.py -->", "# M3 post-hoc error analysis (POST-HOC)", "",
         f"> {POSTHOC_NOTE}", "",
         f"Commit `{prov['git_commit']}` (tracked files modified: {prov['tracked_files_modified']}). Post-hoc script SHA-256:"]
    L += [f"- `{k}`: `{v}`" for k, v in prov["posthoc_scripts_sha256"].items()]
    L += ["", "Hypotheses were written in `docs/M3_ERROR_ANALYSIS_PLAN.md` before any post-hoc script ran.", "",
          "## Hypotheses: did they hold? (post-hoc)", "", "| Item | Hypothesis | Held | Value |", "|---|---|---|---|"]
    for h in hyps:
        L.append(f"| {h['id']} | {h['statement']} | {'yes' if h['held'] else 'no' if h['held'] is False else 'n/a'} | "
                 f"`{json.dumps(h['value'], default=float)[:300]}` |")
    i1 = items["1"]
    L += ["", "## 1. Scene shift (post-hoc)", "", "FP pixel share by class, frames without a person:", "",
          "| Model | " + " | ".join(LABELS) + " | FP pixels |", "|---" * (len(LABELS) + 2) + "|"]
    for m, s in i1["fp_class_shares_no_person_frames"].items():
        L.append(f"| {m} | " + " | ".join(f3(s[c]) for c in LABELS) + f" | {s['fp_pixels']} |")
    L += ["", "Spearman correlations, per episode (post-hoc):", "", "| Model | " + " | ".join(i1["correlations"]["P0"]) + " |",
          "|---" * (len(i1["correlations"]["P0"]) + 1) + "|"]
    for m, c in i1["correlations"].items():
        L.append(f"| {m} | " + " | ".join(f3(v) for v in c.values()) + " |")
    i2 = items["2"]
    L += ["", "## 2. Present-rule sensitivity (post-hoc, for reference; not used to select anything)", "",
          "FPR / present recall / missed slow-or-stop frames. Rules actually used: P0, P1, P1_jitter >= 1 px; P3 >= 300 px (total pixels).", ""]
    for sp in SPLITS:
        L += [f"**{sp}**", "", "| Model | Rule | " + " | ".join(f"{n} px" for n in THRESH) + " |", "|---" * (len(THRESH) + 2) + "|"]
        for m in MODELS:
            for r in ("total_px", "largest_cc"):
                cells = [f"{f3(v['fpr'])} / {f3(v['present_recall'])} / {v['missed_slow_or_stop']}" for v in i2[m][sp][r].values()]
                L.append(f"| {m} | {r} | " + " | ".join(cells) + " |")
        L.append("")
    i3, i4 = items["3"], items["4"]
    L += ["## 3. Camera shift, P0 (post-hoc)", "", f"- Spearman ρ(angle, FP area) = {f3(i3['rho_angle'])}; ρ(translation, FP area) = {f3(i3['rho_translation'])}",
          f"- FP share within 3 px of a background depth edge = {f3(i3['fp_share_within_3px_of_background_depth_edge'])}",
          f"- FP class shares: `{json.dumps(i3['fp_class_shares'], default=float)}`", "",
          "## 4. Depth shift, P0 (post-hoc)", "",
          f"- ρ(noise, FP area) = {f3(i4['rho_noise_fp'])}; ρ(dropout, FP area) = {f3(i4['rho_dropout_fp'])}; "
          f"ρ(garment luminance, person IoU) = {f3(i4['rho_lum_person_iou'])}", ""]
    a, b = items["5"]["5a"], items["5"]["5b"]
    L += ["## 5. test_hard (post-hoc)", "", f"**5a. P0 missed stop frames: {a['missed_stop_frames']}** in episodes {a['episodes']}; "
          f"run lengths {json.dumps(a['run_lengths'])}; replay masks match dataset: {json.dumps(a['replay'])}", "",
          "| Episode | Frame | H | Visible px | Full px | Occlusion | gt_sep (m) | Nearest segment | Near-robot share | Pred px |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in a["frames"]:
        L.append(f"| {r['episode']} | {r['frame']} | {r['htype']} | {r['gt_px']} | {r['full_silhouette_px']} | {f3(r['occlusion'])} | "
                 f"{f3(r['gt_sep'])} | {r['nearest_segment']} | {f3(r['near_robot_frac'])} | {r['pred_px']} |")
    L += ["", f"Median near-robot share: missed {f3(a['near_robot_frac_median_missed'])}, detected stop frames "
          f"{f3(a['near_robot_frac_median_detected_stop'])}; median occlusion of missed frames {f3(a['occlusion_median_missed'])}.", "",
          f"**5b. P1 false-present frames: {b['false_present_frames']}**; per episode `{json.dumps(b['per_episode'])}`; per H type "
          f"`{json.dumps(b['per_htype'])}`; FP class shares `{json.dumps(b['fp_class_shares'], default=float)}`; share of frames from "
          f"below-median light {f3(b['share_frames_from_below_median_light'])} (median light {f3(b['light_median_test_hard'])}).", ""]
    i6 = items["6"]
    L += ["## 6. Longest runs (post-hoc; frames, 10 Hz)", "", "Missed slow-or-stop / false-present:", "",
          "| Model | " + " | ".join(SPLITS) + " |", "|---" * (len(SPLITS) + 1) + "|"]
    for m in MODELS:
        L.append(f"| {m} | " + " | ".join(f"{i6[m][sp]['longest_missed_slow_or_stop_frames']} / {i6[m][sp]['longest_false_present_frames']}"
                                         for sp in SPLITS) + " |")
    i7 = items["7"]
    L += ["", "## 7. Localisation (post-hoc)", "", i7["method"], "", f"Bias: {i7['bias']}", "",
          "Full robot geometry: median error (m) / zone accuracy / true-stop frames estimated safe, slow:", "",
          "| Mask | " + " | ".join(SPLITS) + " |", "|---" * (len(SPLITS) + 1) + "|"]
    for m in ("GT_mask_oracle",) + MODELS:
        c = []
        for sp in SPLITS:
            s = i7["full_geometry"][m][sp]
            c.append(f"{f3(s['error_median_m'])} / {f3(s['zone_accuracy'])} / {s['true_stop_estimated_as']['safe']}, {s['true_stop_estimated_as']['slow']}")
        L.append(f"| {m} | " + " | ".join(c) + " |")
    L += ["", "Secondary (robot visible surface): median error (m):", "", "| Mask | " + " | ".join(SPLITS) + " |", "|---" * (len(SPLITS) + 1) + "|"]
    for m in ("GT_mask_oracle",) + MODELS:
        L.append(f"| {m} | " + " | ".join(f3(i7["visible_surface"][m][sp]["error_median_m"]) for sp in SPLITS) + " |")
    i8 = items["8"]
    L += ["", "## 8. Bootstrap 95% intervals (post-hoc; 2,000 episode resamples within each split)", "",
          "| Model | Split | Pooled IoU | Present recall | FPR | Missed slow-or-stop |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        for sp in SPLITS:
            c = i8["ci95"][m][sp]
            L.append(f"| {m} | {sp} | " + " | ".join(f"{f3(c[k]['point'])} [{f3(c[k]['lo'])}, {f3(c[k]['hi'])}]"
                                                     for k in ("pooled_iou", "present_recall", "fpr", "missed_slow_or_stop")) + " |")
    L += ["", "Paired P1 − P1_jitter (same resampled episodes):", "", "| Split | Pooled IoU | FPR | Present recall |", "|---|---|---|---|"]
    for sp in SPLITS:
        p = i8["paired_P1_minus_P1_jitter"][sp]
        L.append(f"| {sp} | " + " | ".join(f"{f3(p[k]['point'])} [{f3(p[k]['lo'])}, {f3(p[k]['hi'])}]" for k in ("pooled_iou", "fpr", "present_recall")) + " |")
    i9 = items["9"]
    L += ["", "## 9. P3 (post-hoc)", "", f"- FP class shares, all splits: `{json.dumps(i9['fp_class_shares_all_splits'], default=float)}`",
          f"- Test miss rate by border contact: `{json.dumps(i9['test_miss_rate_by_border'])}`",
          f"- Test miss rate by visible-pixel quartile: `{json.dumps(i9['test_miss_rate_by_visible_px_quartile'])}` "
          f"(edges {i9['test_visible_px_quartile_edges']})",
          f"- Test miss rate by H type: `{json.dumps(i9['test_miss_rate_by_htype'], default=float)}`", "",
          "## Figures (post-hoc)", ""] + [f"- `results/posthoc/{n}`" for n in figs]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-features", action="store_true")
    a = ap.parse_args()
    prov = provenance()
    for m in MODELS:
        for sp in SPLITS:
            s = json.loads((RUNS / m / f"{sp}.json").read_text())
            if not s["consistent"]:
                raise SystemExit(f"stage A not consistent for {m} {sp}")
    OUT.mkdir(parents=True, exist_ok=True)
    fpath, gpath, epath = RUNS / "features_frames.parquet", RUNS / "features_gt.parquet", RUNS / "features_episodes.json"
    if a.rebuild_features or not (fpath.exists() and gpath.exists() and epath.exists()):
        ft, gt_t, ep = build_features()
        ft.to_parquet(fpath)
        gt_t.to_parquet(gpath)
        epath.write_text(ep.to_json(orient="records"))
    ft, gt_t = pd.read_parquet(fpath), pd.read_parquet(gpath)
    ep = pd.read_json(epath, orient="records")
    hd = HumanData(load_config("perception.yaml"))
    items, hyps = {}, []
    for key, fn in (("1", lambda: item1(ft, ep)), ("2", lambda: item2(ft)), ("3", lambda: item3(ft, ep)), ("4", lambda: item4(ft, ep)),
                    ("5", lambda: item5(ft, hd)), ("6", lambda: item6(ft)), ("7", lambda: item7(ft, gt_t)), ("8", lambda: item8(ft)),
                    ("9", lambda: item9(ft, ep))):
        print(f"item {key}", flush=True)
        res, h = fn()
        items[key], hyps = res, hyps + h
        write_json(OUT / f"item{key}.json", {**prov, "label": f"POST-HOC item {key}", "hypotheses": h, "results": json.loads(
            json.dumps(res, default=lambda x: x.item() if hasattr(x, "item") else str(x)))})
    write_json(OUT / "hypotheses.json", {**prov, "label": "POST-HOC hypothesis checks", "hypotheses": hyps})
    figs = figures(ft, ep, gt_t)
    (RESULTS / "M3_POSTHOC_ANALYSIS.md").write_text(report(prov, items, hyps, figs))
    print("report written: results/M3_POSTHOC_ANALYSIS.md", flush=True)


if __name__ == "__main__":
    main()
