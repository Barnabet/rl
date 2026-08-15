"""Render episodes as 3D-perspective MP4s, fully on the pod (no display needed).

    python render3d.py cpp:/workspace/cpp/data/checkpoints/stageb/<ts> [-n 1]

Uses pyrender via mesa surfaceless EGL (software GL). Camera tracks the ball
from an elevated broadcast angle. Output: data/renders/<name>-ep<k>-3d.mp4
"""
import argparse
import os
import subprocess
import sys

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pyrender
import trimesh

from rlgym.api import RLGym
from rlgym.rocket_league.common_values import BLUE_TEAM, BOOST_LOCATIONS
from rlgym.rocket_league.done_conditions import AnyCondition, GoalCondition, NoTouchTimeoutCondition, TimeoutCondition
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator, MutatorSequence
from rlgym_tools.rocket_league.shared_info_providers.ball_prediction_provider import BallPredictionProvider

from botlib.actions import TrackedLookupAction
from botlib.eval import _DualObs, _ZeroReward, PRED_LIMIT_SECONDS, PRED_STEP_SECONDS
from render import load

W, H = 960, 540
FPS = 15


def record(policy, timeout, team_size=1, opponent=None):
    """Self-play mirror, or policy (blue) vs opponent (orange) when given."""
    orange = opponent or policy
    engine = RocketSimEngine()
    env = RLGym(
        state_mutator=MutatorSequence(FixedTeamSizeMutator(team_size, team_size), KickoffMutator()),
        obs_builder=_DualObs(policy.obs_builder, orange.obs_builder),
        action_parser=TrackedLookupAction(),
        reward_fn=_ZeroReward(),
        termination_cond=GoalCondition(),
        truncation_cond=AnyCondition(
            TimeoutCondition(timeout_seconds=timeout),
            NoTouchTimeoutCondition(timeout_seconds=30.0),
        ),
        shared_info_provider=BallPredictionProvider(PRED_LIMIT_SECONDS, PRED_STEP_SECONDS),
        transition_engine=engine,
    )
    obs = env.reset()
    policies = {a: policy if env.state.cars[a].team_num == BLUE_TEAM else orange
                for a in env.agents}
    frames, result = [], "timeout"
    while True:
        actions = {a: policies[a].act(obs[a]) for a in obs}
        obs, _, term, trunc = env.step(actions)
        s = env.state
        frames.append({
            "ball": np.asarray(s.ball.position, dtype=float).copy(),
            "cars": [(np.asarray(c.physics.position, dtype=float).copy(),
                      np.asarray(c.physics.rotation_mtx, dtype=float).copy(),
                      c.team_num, float(c.boost_amount), bool(c.is_boosting))
                     for c in s.cars.values()],
            "pads": np.asarray(s.boost_pad_timers, dtype=float).copy(),
        })
        if any(term.values()):
            result = "GOAL-" + ("BLUE" if s.scoring_team == BLUE_TEAM else "ORANGE")
            break
        if any(trunc.values()):
            break
    env.close()
    return frames, result


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = r, u, -f, eye
    return m


# Arena geometry (uu). Corner walls satisfy |x| + |y| = 8064; wall-floor
# transitions are circular fillets. All shell surfaces are built facing INWARD
# with back-face culling on, so any wall between the camera and the field is
# invisible — ball-cam stays usable when the eye is pushed outside the arena.
CEILING = 2044.0
GOAL_HALF_W, GOAL_H, GOAL_Y = 892.755, 642.775, 6000.0
BALL_R = 92.75
OCTANE_EXTENTS = [118.01, 84.2, 36.16]
OCTANE_OFFSET = trimesh.transformations.translation_matrix([13.88, 0.0, 20.75])
FILLET_R, FILLET_SEGS = 260.0, 6
OUTLINE = [(4096, -3968), (4096, 3968), (2944, 5120), (-2944, 5120),
           (-4096, 3968), (-4096, -3968), (-2944, -5120), (2944, -5120)]  # CCW


def material(color, alpha=1.0, emissive=0.0):
    rgb = [color[0] / 255, color[1] / 255, color[2] / 255]
    return pyrender.MetallicRoughnessMaterial(
        baseColorFactor=rgb + [alpha], emissiveFactor=[c * emissive for c in rgb],
        metallicFactor=0.15, roughnessFactor=0.85,
        alphaMode="BLEND" if alpha < 1.0 else "OPAQUE", doubleSided=False)


def quads_to_mesh(quads, color, alpha=1.0):
    verts, faces = [], []
    for q in quads:
        i = len(verts)
        verts.extend(q)
        faces += [[i, i + 1, i + 2], [i, i + 2, i + 3]]
    tm = trimesh.Trimesh(np.array(verts, float), np.array(faces), process=False)
    return pyrender.Mesh.from_trimesh(tm, material=material(color, alpha), smooth=False)


def box_mesh(extents, color, emissive=0.0):
    tm = trimesh.creation.box(extents=extents)
    return pyrender.Mesh.from_trimesh(tm, material=material(color, emissive=emissive),
                                      smooth=False)


def _inward(p0, p1):
    d = np.subtract(p1, p0, dtype=float)[:2]
    d /= np.linalg.norm(d)
    return np.array([-d[1], d[0]])  # left of travel = arena interior (CCW outline)


def wall_quads(p0, p1, z0, z1, inset=0.0):
    n = _inward(p0, p1)
    a0, a1 = np.add(p0, n * inset), np.add(p1, n * inset)
    return [[(a1[0], a1[1], z0), (a0[0], a0[1], z0), (a0[0], a0[1], z1), (a1[0], a1[1], z1)]]


def fillet_quads(p0, p1):
    """Curved wall-floor transition: quarter-circle swept along the wall base."""
    quads = []
    for k in range(FILLET_SEGS):
        t0, t1 = np.pi / 2 * k / FILLET_SEGS, np.pi / 2 * (k + 1) / FILLET_SEGS
        for (oa, za), (ob, zb) in [((FILLET_R * (1 - np.sin(t0)), FILLET_R * (1 - np.cos(t0))),
                                    (FILLET_R * (1 - np.sin(t1)), FILLET_R * (1 - np.cos(t1))))]:
            n = _inward(p0, p1)
            A0, A1 = np.add(p0, n * oa), np.add(p1, n * oa)
            B0, B1 = np.add(p0, n * ob), np.add(p1, n * ob)
            quads.append([(A1[0], A1[1], za), (A0[0], A0[1], za),
                          (B0[0], B0[1], zb), (B1[0], B1[1], zb)])
    return quads


def shell_quads():
    """Inward-facing walls + fillets, with goal-mouth cutouts on the back walls."""
    walls, fillets = [], []
    for i, p0 in enumerate(OUTLINE):
        p1 = OUTLINE[(i + 1) % len(OUTLINE)]
        if p0[1] == p1[1] and abs(p0[1]) == 5120:  # back wall: split around the goal
            y, xs = p0[1], np.sign(p1[0] - p0[0])
            g0, g1 = (-xs * GOAL_HALF_W, y), (xs * GOAL_HALF_W, y)
            for a, b in ((p0, g0), (g1, p1)):
                walls += wall_quads(a, b, FILLET_R, CEILING)
                fillets += fillet_quads(a, b)
            walls += wall_quads(g0, g1, GOAL_H, CEILING)  # lintel above the goal mouth
        else:
            walls += wall_quads(p0, p1, FILLET_R, CEILING)
            fillets += fillet_quads(p0, p1)
    return walls, fillets


def goal_quads(sign):
    """Net box behind y = sign*5120, faces visible from inside the goal/field.
    Returns (back_panel, frame) so the back can glow solid team color."""
    y0, y1, w = sign * 5120, sign * GOAL_Y, GOAL_HALF_W
    back = wall_quads((sign * w, y1), (-sign * w, y1), 0, GOAL_H)
    q = wall_quads((sign * w, y0), (sign * w, y1), 0, GOAL_H)           # +x side
    q += wall_quads((-sign * w, y1), (-sign * w, y0), 0, GOAL_H)        # -x side
    roof = [(w, y0, GOAL_H), (-w, y0, GOAL_H), (-w, y1, GOAL_H), (w, y1, GOAL_H)]
    floor = [(-w, y0, 1.0), (w, y0, 1.0), (w, y1, 1.0), (-w, y1, 1.0)]
    q += [roof if sign > 0 else roof[::-1], floor if sign > 0 else floor[::-1]]
    return back, q


def build_scene(camera="broadcast"):
    scene = pyrender.Scene(bg_color=[0.04, 0.04, 0.08], ambient_light=[0.45, 0.45, 0.45])
    # Floor: octagon fan.
    center = (0.0, 0.0)
    floor = []
    for i, p0 in enumerate(OUTLINE):
        p1 = OUTLINE[(i + 1) % len(OUTLINE)]
        floor.append([(center[0], center[1], 0.0), (center[0], center[1], 0.0),
                      (p0[0], p0[1], 0.0), (p1[0], p1[1], 0.0)])
    scene.add(quads_to_mesh(floor, [30, 95, 45]))
    # Markings: halfway line + center circle, slightly above the floor.
    marks = [[(-4096, -25, 2.0), (4096, -25, 2.0), (4096, 25, 2.0), (-4096, 25, 2.0)]]
    ring = np.linspace(0, 2 * np.pi, 33)
    for a, b in zip(ring[:-1], ring[1:]):
        marks.append([(1120 * np.cos(a), 1120 * np.sin(a), 2.0),
                      (1180 * np.cos(a), 1180 * np.sin(a), 2.0),
                      (1180 * np.cos(b), 1180 * np.sin(b), 2.0),
                      (1120 * np.cos(b), 1120 * np.sin(b), 2.0)])
    scene.add(quads_to_mesh(marks, [230, 230, 230], alpha=0.8))
    walls, fillets = shell_quads()
    scene.add(quads_to_mesh(walls, [125, 135, 155], alpha=0.4))
    scene.add(quads_to_mesh(fillets, [95, 105, 125], alpha=0.55))
    ceil = [(4096, -5120, CEILING), (-4096, -5120, CEILING),
            (-4096, 5120, CEILING), (4096, 5120, CEILING)]  # wound face-down
    scene.add(quads_to_mesh([ceil], [80, 85, 100], alpha=0.15))
    # Goals: blue defends -y, orange +y. Bright solid back panel, dark frame.
    for sign, col in ((-1, [60, 100, 255]), (1, [255, 140, 50])):
        back, frame = goal_quads(sign)
        scene.add(quads_to_mesh(back, col))
        scene.add(quads_to_mesh(frame, [45, 48, 58], alpha=0.85))
    # Boost pads (visibility toggled per-frame from recorded timers).
    pad_nodes = []
    for x, y, z in BOOST_LOCATIONS:
        big = z > 70
        tm = trimesh.creation.cylinder(radius=80 if big else 40, height=16 if big else 10)
        mesh = pyrender.Mesh.from_trimesh(
            tm, material=material([255, 220, 60] if big else [190, 170, 70]), smooth=False)
        pad_nodes.append(scene.add(
            mesh, pose=trimesh.transformations.translation_matrix([x, y, 8 if big else 5])))
    ball_tm = trimesh.creation.uv_sphere(radius=BALL_R)
    ball_node = scene.add(pyrender.Mesh.from_trimesh(ball_tm, material=material([235, 235, 235])))
    shadow_tm = trimesh.creation.cylinder(radius=85, height=2)
    shadow_node = scene.add(pyrender.Mesh.from_trimesh(
        shadow_tm, material=material([10, 20, 12], alpha=0.55), smooth=False))
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=3.5),
              pose=look_at([0, -3000, 6000], [0, 0, 0]))
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=1.5),
              pose=look_at([2000, 3500, 5000], [0, 0, 0]))
    cam_node = scene.add(pyrender.PerspectiveCamera(yfov=np.deg2rad(55 if camera != "car" else 75)))
    return scene, ball_node, shadow_node, pad_nodes, cam_node


def car_pose(pos, rot):
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = pos
    return m


CABIN_OFFSET = trimesh.transformations.translation_matrix([-22.0, 0.0, 50.0])
FLAME_OFFSET = trimesh.transformations.translation_matrix([-82.0, 0.0, 20.0])
TRAIL_LEN, TRAIL_AGE = 10, 12  # dots per car, frames before a dot fades out
BAR_LEN, BAR_Z = 120.0, 95.0


def billboard_yaw(center, eye):
    """Rotation that turns the bar's thin axis toward the camera (yaw only)."""
    v = np.subtract(center, eye)[:2]
    n = np.linalg.norm(v)
    v = v / n if n > 1.0 else np.array([0.0, 1.0])
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 3] = [v[0], v[1], 0.0], [-v[1], v[0], 0.0], center
    return m


def render_episode(frames, out_path, camera="broadcast", follow_idx=0):
    scene, ball_node, shadow_node, pad_nodes, cam_node = build_scene(camera)
    cars = []
    for pos, rot, team, _boost, _boosting in frames[0]["cars"]:
        color = [70, 120, 255] if team == BLUE_TEAM else [255, 140, 40]
        shadow_tm = trimesh.creation.cylinder(radius=62, height=2)
        trail = [scene.add(pyrender.Mesh.from_trimesh(
            trimesh.creation.uv_sphere(radius=16, count=(8, 8)),
            material=material([255, 190, 60], alpha=0.5)))
            for _ in range(TRAIL_LEN)]
        for t in trail:
            t.mesh.is_visible = False
        cars.append({
            "body": scene.add(box_mesh(OCTANE_EXTENTS, color), pose=car_pose(pos, rot)),
            "cabin": scene.add(box_mesh([58, 62, 26], [c * 0.45 for c in color])),
            "shadow": scene.add(pyrender.Mesh.from_trimesh(
                shadow_tm, material=material([10, 20, 12], alpha=0.55), smooth=False)),
            "bar_bg": scene.add(box_mesh([4, BAR_LEN + 8, 26], [25, 28, 34])),
            "bar_fill": scene.add(box_mesh([6, 1.0, 20], [255, 210, 40], emissive=0.9)),
            "flame": scene.add(box_mesh([70, 26, 26], [255, 170, 40])),
            "trail": trail, "trail_age": [TRAIL_AGE] * TRAIL_LEN, "trail_i": 0,
        })
    r = pyrender.OffscreenRenderer(W, H)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-b:v", "2000k", out_path],
        stdin=subprocess.PIPE)
    smooth_eye = None
    for f in frames:
        ball = f["ball"]
        if camera == "car":
            # Ball-cam: behind the followed car, car between camera and ball.
            car_p = f["cars"][follow_idx][0]
            away = car_p - ball
            d = np.linalg.norm(away[:2])
            away = away / d if d > 1.0 else np.array([0.0, -1.0, 0.0])
            eye = car_p + away * 420
            eye[2] = car_p[2] + 160
            target = ball
        else:
            eye = np.array([ball[0] * 0.6, ball[1] * 0.6 - 3800, 1900])
            target = np.array([ball[0], ball[1], 250.0])
        smooth_eye = eye if smooth_eye is None else 0.65 * smooth_eye + 0.35 * eye
        scene.set_pose(cam_node, look_at(smooth_eye, target))
        scene.set_pose(ball_node, trimesh.transformations.translation_matrix(ball))
        scene.set_pose(shadow_node, trimesh.transformations.translation_matrix(
            [ball[0], ball[1], 3.0]))
        for car, (pos, rot, _team, boost, boosting) in zip(cars, f["cars"]):
            m = car_pose(pos, rot)
            scene.set_pose(car["body"], m @ OCTANE_OFFSET)
            scene.set_pose(car["cabin"], m @ CABIN_OFFSET)
            scene.set_pose(car["shadow"], trimesh.transformations.translation_matrix(
                [pos[0], pos[1], 2.5]))
            # Boost bar: yaw-billboarded toward the camera, fill left-anchored.
            bar = billboard_yaw([pos[0], pos[1], pos[2] + BAR_Z], smooth_eye)
            scene.set_pose(car["bar_bg"], bar)
            frac = max(boost / 100.0, 0.01)
            fill = trimesh.transformations.translation_matrix(
                [-4.0, -BAR_LEN / 2 + BAR_LEN * frac / 2, 0.0]) @ np.diag(
                [1.0, BAR_LEN * frac, 1.0, 1.0])
            scene.set_pose(car["bar_fill"], bar @ fill)
            # Boost flame + trail dots.
            car["flame"].mesh.is_visible = boosting
            if boosting:
                scene.set_pose(car["flame"], m @ FLAME_OFFSET)
                i = car["trail_i"] % TRAIL_LEN
                car["trail_i"] += 1
                tail = m @ FLAME_OFFSET
                scene.set_pose(car["trail"][i], trimesh.transformations.translation_matrix(
                    tail[:3, 3]))
                car["trail"][i].mesh.is_visible = True
                car["trail_age"][i] = 0
            for i in range(TRAIL_LEN):
                car["trail_age"][i] += 1
                if car["trail_age"][i] > TRAIL_AGE:
                    car["trail"][i].mesh.is_visible = False
        for node, timer in zip(pad_nodes, f["pads"]):
            node.mesh.is_visible = timer <= 0.0
        color, _ = r.render(scene)
        ff.stdin.write(color.astype(np.uint8).tobytes())
    ff.stdin.close()
    ff.wait()
    r.delete()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("-n", type=int, default=1)
    p.add_argument("--timeout", type=float, default=45.0)
    p.add_argument("--camera", choices=["broadcast", "car"], default="broadcast")
    p.add_argument("--teams", type=int, default=1, choices=(1, 2, 3), help="cars per team")
    p.add_argument("--vs", default=None,
                   help="opponent spec for the orange team (e.g. 'nexto', 'cpp:<dir>'); "
                        "our checkpoint plays blue")
    p.add_argument("--argmax", action="store_true",
                   help="greedy actions for the blue policy (opponent stays sampled); "
                        "renders the policy's intent without sampling noise")
    args = p.parse_args()
    policy = load(args.checkpoint, argmax=args.argmax)
    opponent = load(args.vs) if args.vs else None
    os.makedirs("data/renders", exist_ok=True)
    safe = policy.name.replace("/", "_")
    for ep in range(args.n):
        frames, result = record(policy, args.timeout, team_size=args.teams, opponent=opponent)
        tag = f"-{args.teams}v{args.teams}" if args.teams > 1 else ""
        if opponent:
            tag += f"-vs-{opponent.name.replace('/', '_')}"
        if args.argmax:
            tag += "-argmax"
        out = f"data/renders/{safe}-ep{ep + 1}-3d{tag}{'-carcam' if args.camera == 'car' else ''}.mp4"
        render_episode(frames, out, camera=args.camera)
        print(f"{out}  ({len(frames)} frames, {len(frames)/FPS:.1f}s, {result})")


if __name__ == "__main__":
    main()
