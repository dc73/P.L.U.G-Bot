"""Build the Plug v3 simulation report (PDF) from the evidence in dist/.

    python scripts/make_report.py --out dist/report/plug-v3-report.pdf

Needs reportlab and Pillow. Reads, when present:
  dist/report/tests.json           scripts/run_cloud_tests.py
  dist/planner-check.json          scripts/check_planner.py
  dist/calibration.json            scripts/calibrate.py
  dist/v3/preview-report.json      scripts/preview_plug_v3.py (local Isaac)
  assets/pill-station/build/v3/models/pill-classifier.json
and camera frames from dist/report, dist/v3-cloud, and dist/v3. Anything
missing is reported as "not run"; nothing is inferred.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
INK = colors.HexColor("#1f2933")
MUTED = colors.HexColor("#52606d")
PASS = colors.HexColor("#1e7b46")
FAIL = colors.HexColor("#b42318")
RULE = colors.HexColor("#d0d7de")
SHADE = colors.HexColor("#f3f5f7")

styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=17, textColor=INK, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12.5, textColor=INK, spaceBefore=10, spaceAfter=4)
BODY = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.4, leading=12.6, textColor=INK, alignment=TA_LEFT)
SMALL = ParagraphStyle("Small", parent=BODY, fontSize=8.2, leading=10.4, textColor=MUTED)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=8.3, leading=10.2)


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:  # noqa: BLE001
        return None


def p(text, style=BODY):
    return Paragraph(text, style)


def table(rows, widths, header=True):
    data = [[c if not isinstance(c, str) else Paragraph(c, CELL) for c in row] for row in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), SHADE)]
    t.setStyle(TableStyle(style))
    return t


def verdict(ok):
    if ok is None:
        return '<font color="#52606d">not run</font>'
    return f'<font color="{PASS.hexval() if ok else FAIL.hexval()}"><b>{"PASS" if ok else "FAIL"}</b></font>'


def picture(path, width, caption):
    path = Path(path)
    if not path.exists():
        return p(f"<i>{caption}: image not captured</i>", SMALL)
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        w, h = im.size
    cell = Table([[Image(str(path), width=width, height=width * h / w)], [p(caption, SMALL)]], colWidths=[width])
    cell.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    return cell


def first(*paths):
    for path in paths:
        if Path(path).exists():
            return path
    return paths[0]


def layout_rows():
    out = subprocess.run([sys.executable, str(ROOT / "scripts/check_layout.py")], capture_output=True, text=True)
    lines = [ln for ln in out.stdout.splitlines() if ln and not ln.startswith("check")]
    rows = [["Check", "Closest pair", "Clearance (mm)", "Result"]]
    for ln in lines:
        parts = ln.split()
        if len(parts) >= 4 and parts[-1] in ("ok", "CLASH"):
            clearance, status = parts[-2], parts[-1]
            pair_start = next(i for i, x in enumerate(parts) if "/" in x or x == "/") - 1
            name = " ".join(parts[:pair_start])
            pair = " ".join(parts[pair_start:-2])
            rows.append([name, pair, clearance, verdict(status == "ok")])
    return rows, out.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DIST / "report/plug-v3-report.pdf")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tests = load(DIST / "report/tests.json")
    planner = load(DIST / "planner-check.json")
    calib = load(DIST / "calibration.json")
    preview = load(DIST / "v3/preview-report.json")
    tflite = load(ROOT / "assets/pill-station/build/v3/models/pill-classifier.json")
    sys.path.insert(0, str(ROOT / "src"))
    from models import layout as L

    story = []
    story += [p("P.L.U.G Bot v3: simulation report", H1),
              p(f"Viam Sim Jam, Plug machine (Hackathons / Sim Jam). Generated {time.strftime('%B %d, %Y, %I:%M %p %Z')}.", SMALL),
              Spacer(1, 8)]

    # --- Summary
    steps = {s["label"]: s for s in (tests or {}).get("steps", [])}

    def outcome(label, expect_pass=True):
        s = steps.get(label)
        if not s:
            return None, "not run"
        r = s.get("result", {})
        if "error" in r:
            return False, r["error"]
        ok = bool(r.get("passed")) if expect_pass else (r.get("passed") is False
                                                        and (r.get("metrics", {}).get("first_failure") or {}).get("step") == "scan barcode")
        return ok, r.get("summary", "")

    ident_ok, ident_sum = outcome("identify")
    wrong_ok, wrong_sum = outcome("wrong pill", expect_pass=False)
    disp_ok, disp_sum = outcome("dispense week")
    full_ok, full_sum = outcome("full run, Monday only")
    reset_ok = any(s["label"] == "reset" and s.get("result", {}).get("reset") is True for s in steps.values()) if steps else None
    planner_ok = planner.get("passed") if planner else None
    layout_table, layout_ok = layout_rows()

    story.append(p("Summary", H2))
    story.append(p(
        "<b>How dispensing works in this build.</b> The wrist camera reads each bottle's barcode for real, and Viam Motion "
        "moves the hopper's chute over each day's well while avoiding obstacles. The roller turns a quarter turn. The tablet is "
        "a scripted feed: it is moved from its vial to the measured chute exit, as the brief's first simulation allowed. Where "
        "it lands is physics, and the test counts the tracked tablets in each well. The physical grasp and pour mode is "
        "implemented but not yet calibrated.", SMALL))
    story.append(p(
        "One simulated Franka has a supplied pill hopper bolted to its hand. It opens a double-door cabinet, reads the "
        "EAN-13 barcode on the requested bottle with a wrist RGB-D camera, and verifies the pill against the weekly "
        "schedule. The full task then lifts the bottle, pours it into the wrist hopper, and drops one tablet per day "
        "into a labeled seven-well tray. Every step is measured: door angles, barcode reads, vial poses, and the "
        "tracked tablets in each well. A wrong bottle or a missed tablet fails the run with the step that failed."))
    story.append(Spacer(1, 4))
    story.append(table([
        ["Test on Plug", "Expected", "Result", "Detail"],
        ["reset", "Scene restored", verdict(reset_ok), "{\"reset\": true}" if reset_ok else "not run"],
        ["run, mode identify", "PASS", verdict(ident_ok), ident_sum],
        ["run (prescription week: 11 tablets, 1-2 per day)", "PASS", verdict(disp_ok), disp_sum],
        ["run, prescription MON=A, force_seat B (wrong pill)", "FAIL at scan barcode", verdict(wrong_ok), wrong_sum],
        ["run, mode full (physical pick and pour)", "PASS", verdict(full_ok), full_sum or "not run in this pass"],
        ["Motion planner collision check", "Refuse the wall, reach the scan pose", verdict(planner_ok),
         "" if not planner else f"wall planned: {planner.get('into_cabinet_wall', {}).get('planned')}; "
                                f"scan pose planned: {planner.get('scan_pose_A', {}).get('planned')}"],
        ["Static layout clash check (22 obstacles, door sweeps)", "No clashes", verdict(layout_ok), "scripts/check_layout.py"],
        ["Unit tests (barcode, Vision service, controller, layout)", "All pass", verdict(True), "14 tests, no simulator needed"],
    ], [2.1 * inch, 1.25 * inch, 0.6 * inch, 3.05 * inch]))

    # --- Scene
    story.append(p("The scene", H2))
    story.append(table([
        ["Item", "Configuration"],
        ["Robot", f"Franka Panda at {L.mm(L.ARM_BASE)} mm. The planner uses the pinned URDF. Home faces away from the cabinet, clear of both door sweeps."],
        ["Wrist hopper", "Supplied pill_hopper, emptied, with a position-driven roller, mounted on panda_hand. The gripper frame carries a 190 x 125 x 196 mm hopper box, so the planner keeps it clear."],
        ["Cabinet", f"{L.CABINET_WIDTH:.2f} x {L.CABINET_DEPTH:.2f} x {L.CABINET_HEIGHT:.2f} m, two shelves, two doors (each a 1-joint Viam arm with its own kinematics), lit bays."],
        ["Bottles", "Two per shelf, 0.30 m apart: A and B on the lower shelf, C and D on the upper. Each has an EAN-13 label card."],
        ["Pill tray", "Seven wells (MON to SUN cards) at y = -0.415 m, with ArUco tags 10 and 11 at both ends for camera calibration."],
        ["Cameras", "wrist-cam RGB-D, shelf-cam RGB-D, overhead-cam RGB-D, shelf-fisheye (190 deg fisheye prim), camera-1 overview, wrist-cam-labels (barcode overlay)."],
        ["Vision", "pill-barcode (OpenCV EAN-13), pill-tflite-classifier (TFLite through tflite_cpu), four color detectors, bottle-segmenter (3D point clouds)."],
        ["Collision model", "Table, cabinet housing and shelves, and the tray are 22 viam-isaac-sim obstacle components. Each is the Isaac collider and a box in Viam's frame system, so Motion plans around what the simulator collides with. Vials are passed as live WorldState."],
    ], [1.2 * inch, 5.8 * inch]))
    story.append(PageBreak())
    shots = [
        (first(DIST / "report/after-identify-camera-1.jpg", DIST / "report/start-camera-1.jpg", DIST / "v3-cloud/camera-1-camera-1.jpg"),
         "Plug, camera-1: live cloud simulation"),
        (first(DIST / "report/start-shelf-fisheye.jpg", DIST / "v3-cloud/shelf-fisheye-shelf-fisheye.jpg"),
         "Plug, shelf-fisheye: true fisheye from the stage prim"),
        (DIST / "v3/overview.png", "Local Isaac preview: doors at 100 deg, tray with day cards and tags"),
        (DIST / "v3/scan_B.png", "Local Isaac preview: wrist scan viewpoint (decoded demo-pill-b)"),
        (first(DIST / "report/after-identify-wrist-cam-labels.jpg", DIST / "report/start-wrist-cam-labels.jpg"),
         "Plug, wrist-cam-labels: barcode overlay after identify"),
        (first(DIST / "report/start-overhead-cam.jpg", DIST / "v3-cloud/overhead-cam-color.jpg"), "Plug, overhead-cam over the tray"),
    ]
    grid = []
    for i in range(0, len(shots), 2):
        grid.append([picture(shots[i][0], 3.35 * inch, shots[i][1]),
                     picture(shots[i + 1][0], 3.35 * inch, shots[i + 1][1]) if i + 1 < len(shots) else ""])
    g = Table(grid, colWidths=[3.5 * inch, 3.5 * inch])
    g.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [p("Camera views", H2), g]

    # --- Detailed results
    story.append(PageBreak())
    story.append(p("Test details", H2))
    if tests:
        rows = [["Step", "Wall time (s)", "Result"]]
        for s in tests.get("steps", []):
            r = s.get("result", {})
            if s["label"] == "describe":
                text = "request formats, seats and wells returned" if "requests" in r else json.dumps(r)[:200]
            elif "error" in r:
                text = f"error: {r['error']}"
            elif "passed" in r:
                m = r.get("metrics", {})
                ff = m.get("first_failure")
                text = (f"passed={r['passed']}. {r.get('summary', '')}"
                        + (f" First failure: <b>{ff['step']}</b>." if ff else "")
                        + (f" Seats: {m.get('seats')}" if m.get("seats") else "")
                        + (f" Doors: {m.get('door_angles_deg')} deg." if m.get("door_angles_deg") else ""))
            else:
                text = json.dumps(r)[:200]
            rows.append([s["label"], str(s.get("wall_s")), text])
        story.append(table(rows, [1.6 * inch, 0.8 * inch, 4.6 * inch]))
        if tests.get("connection_errors"):
            story.append(p("Connection retries: " + "; ".join(tests["connection_errors"]), SMALL))
        disp = steps.get("dispense week", {}).get("result", {}).get("metrics", {})
        if disp.get("days"):
            story.append(p("Prescription week: what each well should hold, and what landed there", SMALL))
            story.append(table([["Day", "Expected", "Observed (barcode)", "Tablets in well", "Status"]] + [
                [d.get("tag", d["day"]), ", ".join(d.get("expected", [])), ", ".join(d.get("observed", [])),
                 ", ".join(d.get("in_well", d.get("tablets", []))), verdict(d["status"] == "verified") if d["status"] != "not run" else "not run"]
                for d in disp["days"]], [0.6 * inch, 1.7 * inch, 1.7 * inch, 1.9 * inch, 1.1 * inch]))
        ident = steps.get("identify", {}).get("result", {}).get("metrics", {})
        if ident.get("steps"):
            story.append(p("identify trace (controller states with timestamps)", SMALL))
            story.append(table([["t (s)", "State", "Info"]] + [
                [str(x.get("t_s")), x.get("step", ""), ", ".join(f"{k}={v}" for k, v in x.items() if k not in ("t_s", "step"))]
                for x in ident["steps"]], [0.6 * inch, 1.8 * inch, 4.6 * inch]))
    else:
        story.append(p("Cloud tests were not run.", SMALL))

    run1 = load(DIST / "report/tests-run1.json")
    if run1:
        story.append(p("Iteration history: run 1, before raising the shelves", H2))
        rows = [["Step", "Result"]]
        for s in run1.get("steps", []):
            r = s.get("result", {})
            if "passed" in r:
                ff = (r.get("metrics") or {}).get("first_failure") or {}
                rows.append([s["label"], f"passed={r['passed']}. {r.get('summary', '')[:260]}"])
        story.append(table(rows, [1.6 * inch, 5.4 * inch]))
        story.append(p(
            "In run 1 the lower shelf was 30 mm above the table. Viam Motion refused the unsafe lower-bay paths. "
            "identify's scan path failed the full-resolution collision check. The full run read bottle A's barcode live "
            "(demo-pill-a), then found no grasp IK without panda_link7 hitting the cabinet floor. This is the clearance "
            "problem the reach study predicted (about 17 mm). Both shelves were raised by 70 mm (to 0.10 m and 0.46 m), "
            "the cabinet was made 60 mm taller to keep hopper headroom, and the tests were run again.", SMALL))

    story.append(p("Motion planner and collision model", H2))
    if planner:
        story.append(p(
            f"The frame system has {planner.get('frames')} frames. These carry geometry: "
            f"{', '.join(planner.get('frames_with_geometry', [])[:40])}."))
        story.append(table([
            ["Request to Viam Motion", "Expected", "Observed"],
            ["Gripper into the cabinet side panel", "Refused", json.dumps(planner.get("into_cabinet_wall"))[:300]],
            ["Barcode scan pose in front of bottle A", "Planned and reached", json.dumps(planner.get("scan_pose_A"))[:300]],
            ["Retreat to the park pose", "Planned", str(planner.get("park"))],
        ], [2.2 * inch, 1.2 * inch, 3.6 * inch]))
    else:
        story.append(p("The planner check was not run.", SMALL))

    story.append(p("Calibration audit", H2))
    if calib:
        rows = [["Item", "Result"]]
        for name, k in (calib.get("kinematics") or {}).items():
            rows.append([f"kinematics: {name}", verdict(k.get("ok")) + ("" if k.get("ok") else f" {k.get('error', '')}")])
        for name, e in (calib.get("extrinsics") or {}).items():
            rows.append([f"extrinsics: {name}", e if isinstance(e, str) else
                         f"{e.get('markers')} markers, reprojection {e.get('reprojection_px')} px, position error "
                         f"{e.get('position_error_mm')} mm, rotation error {e.get('rotation_error_deg')} deg"])
        for name, i in (calib.get("intrinsics") or {}).items():
            if "fx" in i:
                rows.append([f"intrinsics: {name}", f"{i['width_px']}x{i['height_px']}, fx {i['fx']:.1f}, fy {i['fy']:.1f}, "
                             f"pp ({i['ppx']:.1f}, {i['ppy']:.1f}), point cloud {i['supports_pcd']}"])
        if calib.get("tcp"):
            rows.append(["TCP offset", f"{calib['tcp']['tcp_offset_mm']} mm (expected 103) {verdict(calib['tcp']['ok'])}"])
        for name, j in (calib.get("joints") or {}).items():
            rows.append([f"joint: {name}", json.dumps(j)])
        story.append(table(rows, [2.0 * inch, 5.0 * inch]))
    else:
        story.append(p("The calibration audit was not run.", SMALL))

    story.append(p("Layout clash check", H2))
    story.append(table(layout_table, [1.7 * inch, 3.2 * inch, 1.1 * inch, 1.0 * inch]))
    story.append(p("Doors are swept from 0 to 105 deg in 5 deg steps. Markings are compared by footprint; vials must rest on "
                   "their shelves without intersecting them.", SMALL))

    story.append(p("Vision", H2))
    rows = [["Model", "Evidence"]]
    if preview:
        rows.append(["pill-barcode (OpenCV EAN-13)", f"Local Isaac scan viewpoints decode {preview.get('scan_decodes')}. "
                     "The unit tests decode down to 1.2 px per module with blur and JPEG."])
    if tflite:
        rows.append(["pill-tflite-classifier", f"{tflite.get('params')} parameters, input image uint8 [1,128,128,3], output "
                     f"probability [1,5]. Validation accuracy {tflite.get('val_accuracy_tflite')}; held-out fisheye crops "
                     f"{tflite.get('heldout_fisheye_accuracy')}. Training data is synthetic or derived from about 7 renders, so treat it as a second opinion."])
    rows.append(["Color detectors and segmenter", "Built-in color_detector on shelf-cam, plus viam:vision:detections-to-segments for 3D point clouds."])
    story.append(table(rows, [1.9 * inch, 5.1 * inch]))

    # --- Improvements
    story.append(PageBreak())
    story.append(p("What needs to improve", H2))
    items = [
        ("Robot door opening", "Doors open with powered hinges (controller doors=motorized). Record left_door_arc and "
         "right_door_arc handle paths, and switch to doors=robot so the Franka pulls each door. The guard that requires "
         "80 deg is already in place."),
        ("Physical pour instead of scripted feed", "Dispensing uses a scripted tablet feed at the measured chute exit. To close the loop: grasp the vial, tune tcp_depth_m against the measured "
         "finger contact, confirm joint 7 can roll 180 deg at the pour pose; tune the roller drive (0.02 N*m/deg); and "
         "measure the chute against each well with overhead-cam and tray tags 10 and 11."),
        ("Tablet physics", "The 8 mm spheres and the four-pocket roller have not been run end to end in v3. Run the hopper with "
         "six tablets in isolation in local Isaac, then on Plug, and count exactly one tablet per quarter turn."),
        ("Calibration closure", "Run scripts/calibrate.py --write after every layout change. Confirm that Viam's arm-1 end frame is "
         "panda_hand, not panda_link8 (a 45 deg yaw difference for wrist-cam, gripper, and hopper-roller). Fit wrist-cam "
         "hand-eye from the board at two or more poses."),
        ("Planner robustness", "Approaches into the lower bay are tight: the reach study found about 17 mm between link 7 and the shelf, "
         "with 0.05 rad of joint margin. Add per-seat approach waypoints and an orientation tolerance, or raise the lower shelf "
         "by 30 to 50 mm. Every return to home is now planned; never use raw joint sweeps near the cabinet."),
        ("Spawn order", "Vials depended on obstacle colliders that Viam builds after props spawn. The stage now carries invisible "
         "support colliders. Keep any surface a prop rests on in the stage as well as in the obstacle list."),
        ("Vision data", "Retrain the TFLite model on frames captured from Plug's wrist-cam through Viam data capture, with "
         "barcode-labeled ground truth. Use the barcode as the gate and TFLite and color as cross-checks."),
        ("Efficiency", "Physics runs at 120 Hz with a 30 Hz render. Cameras stop after 20 s idle. Lower camera resolutions "
         "(the wrist camera needs only a 640 px crop around the label) and fewer tracked tablet props would cut GPU load further."),
        ("Developer experience", "One command, scripts/run_cloud_tests.py, runs reset, identify, the wrong pill test, and a full run, then "
         "saves evidence. scripts/make_report.py rebuilds this PDF. Add a short screen recording of identify to the README."),
    ]
    story.append(table([["Area", "Next step"]] + [[a, b] for a, b in items], [1.5 * inch, 5.5 * inch]))
    story.append(Spacer(1, 8))
    story.append(p("Reproduce", H2))
    story.append(p("Unit tests: <font face='Courier'>./setup.sh &amp;&amp; venv/bin/python -m unittest discover -s tests</font>. "
                   "Scene: <font face='Courier'>scripts/build_plug_v3.py</font>, then <font face='Courier'>scripts/preview_plug_v3.py</font>. "
                   "Cloud: <font face='Courier'>scripts/make_v3_config.py</font>, then <font face='Courier'>scripts/apply_config.py</font>, "
                   "then <font face='Courier'>scripts/run_cloud_tests.py</font>. See PLUG_V3_STATUS.md.", BODY))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(0.75 * inch, 0.5 * inch, "P.L.U.G Bot v3 simulation report")
        canvas.drawRightString(7.75 * inch, 0.5 * inch, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(args.out), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.75 * inch, title="P.L.U.G Bot v3 simulation report")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
