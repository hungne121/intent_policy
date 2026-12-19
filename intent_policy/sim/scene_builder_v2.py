"""Build an in-memory MJCF scene for one scenario from its (merged) scene configuration.

The UR3e/SusGrip robot, table and physics options come unchanged from `assets/scene.xml`;
this module adds the task objects (cubes, cups), the zone tape markers of configs/layout.yaml, the human
mannequin (HY-Motion wooden model segments + invisible distance proxies), cameras, lights, the floor height
and table legs. Object poses are set per episode by the scenario.
"""

import hashlib
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from intent_policy.sim.base_env import ROOT


def _fmt(values) -> str:
    return ' '.join(f'{float(v):.6g}' for v in np.atleast_1d(values))


def _sub(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k: v if isinstance(v, str) else _fmt(v) for k, v in attrs.items()})


def look_at_xyaxes(pos, target, up=(0.0, 0.0, 1.0)) -> str:
    """MuJoCo camera looks along -z_cam; return 'x_cam y_cam' axes for a look-at camera."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    if np.linalg.norm(x) < 1e-6:  # looking straight down: image x = world +X
        x = np.cross(f, (0.0, 1.0, 0.0))
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return _fmt(np.r_[x, y])


def resolve_color(spec, palette) -> list[float]:
    return list(palette[spec]) if isinstance(spec, str) else list(spec)


def object_half_height(obj: dict) -> float:
    shape, size = obj['shape'], obj['size']
    if shape == 'cup':
        return float(size[1]) / 2
    if shape == 'tray':
        return float(size[2]) / 2
    if shape == 'sponge':  # resting on its pad
        return float(size[2])
    return float(size[-1] if shape in ('box', 'cylinder', 'cross', 'ellipsoid') else size[0])


def object_geoms(key: str, obj: dict) -> list[dict]:
    """Geoms of one task object. 'cross' = two crossing boxes (size: arm half-length,
    arm half-width, half-height); the first geom is named `<key>_geom` and carries the colour."""
    if obj['shape'] == 'cross':
        a, w, h = obj['size']
        return [
            dict(name=f'{key}_geom', type='box', size=[a, w, h]),
            dict(name=f'{key}_geom2', type='box', size=[w, a, h]),
        ]
    if obj['shape'] == 'cup':  # open thin-walled cup (size: outer radius, height), body origin at mid-height
        r, h = obj['size']
        t = float(obj.get('wall', 0.004))
        geoms = [dict(name=f'{key}_geom', type='cylinder', size=[r, t / 2], pos=[0, 0, -h / 2 + t / 2])]
        if obj.get('floor_collision') == 'box':
            # C4 (docs/PIF.md §8.13, 03/11): MuJoCo collides box-cylinder pairs with its general convex collider; items
            # resting on the cylinder floor sank 1.2-2.6 mm. The cylinder stays as the visible floor (no collision, its
            # mass share kept) and four flat boxes at the same height and thickness, turned 0 / 45 / 90 / 135 deg,
            # collide instead (box-box): their union covers the inside of the walls (radius r - t; corners within the
            # wall ring), so the usable floor is unchanged. Massless, invisible.
            geoms[0].update(contype='0', conaffinity='0')
            L = r - t
            w = L * np.tan(np.pi / 8)
            for j in range(4):
                geoms.append(
                    dict(
                        name=f'{key}_floor_{j}',
                        type='box',
                        size=[L, w, t / 2],
                        pos=[0, 0, -h / 2 + t / 2],
                        euler=[0, 0, j * np.pi / 4],
                        mass='0',
                        rgba='0 0 0 0',
                    )
                )
        for j in range(16):
            a = 2 * np.pi * j / 16
            geoms.append(
                dict(
                    name=f'{key}_wall_{j}',
                    type='box',
                    size=[t / 2, np.pi * r / 16 * 1.1, h / 2],
                    pos=[(r - t / 2) * np.cos(a), (r - t / 2) * np.sin(a), 0.0],
                    euler=[0, 0, a],
                )
            )
        return geoms
    if obj['shape'] == 'tray':
        # v10 C4 (PIF §8.13 decision 04/11 15:35): a shallow open tray (size: outer half-x, half-y, height; `wall`
        # thickness, floor as thick) with a handle on its +y side (the robot's), flush with the rim: `handle` = [length,
        # half-width, half-thickness]; body origin at mid-height
        hx, hy, h = (float(v) for v in obj['size'])
        t = float(obj.get('wall', 0.004))
        L, hw, ht = (float(v) for v in obj['handle'])
        z0 = -h / 2 + t / 2
        return [
            dict(name=f'{key}_geom', type='box', size=[hx, hy, t / 2], pos=[0, 0, z0]),
            dict(name=f'{key}_wall_0', type='box', size=[t / 2, hy, h / 2], pos=[hx - t / 2, 0, 0]),
            dict(name=f'{key}_wall_1', type='box', size=[t / 2, hy, h / 2], pos=[-hx + t / 2, 0, 0]),
            dict(name=f'{key}_wall_2', type='box', size=[hx - t, t / 2, h / 2], pos=[0, hy - t / 2, 0]),
            dict(name=f'{key}_wall_3', type='box', size=[hx - t, t / 2, h / 2], pos=[0, -hy + t / 2, 0]),
            dict(name=f'{key}_handle', type='box', size=[hw, L / 2, ht], pos=[0, hy + L / 2, h / 2 - ht]),
        ]
    if obj['shape'] == 'sponge':
        # v11 C2 (49/QĐ-DL): a sponge pad (size: half x, y, z) with a handle box on top (`handle`: half x, y, z; colour
        # `handle_color`) that the gripper holds; body origin at the pad centre
        hx, hy, hz = (float(v) for v in obj['size'])
        a, b, c = (float(v) for v in obj['handle'])
        return [
            dict(name=f'{key}_geom', type='box', size=[hx, hy, hz]),
            dict(
                name=f'{key}_handle',
                type='box',
                size=[a, b, c],
                pos=[0, 0, hz + c],
                **({'rgba': obj['handle_color']} if 'handle_color' in obj else {}),
            ),
        ]
    if obj.get('collision'):
        # 13/12/2026 (configs/scene/common.yaml collision_override): the visible shape is kept (camera images unchanged), the
        # contacts come from an invisible geom of another shape (I2 cake: round ellipsoid -> flat-sided box)
        c = obj['collision']
        return [
            dict(name=f'{key}_geom', type=obj['shape'], size=obj['size'], contype='0', conaffinity='0', mass='0'),
            dict(name=f'{key}_collision', type=c['type'], size=c['size'], rgba='0 0 0 0'),
        ]
    return [dict(name=f'{key}_geom', type=obj['shape'], size=obj['size'])]


GRIPPER_BODY = 'sus2f_base_link'


def weld_name(body: str) -> str:
    return f'human_grasp_{body}'


def robot_weld_name(body: str) -> str:
    return f'robot_grasp_{body}'


MARKER_RGBA = {
    'place': '0.20 0.45 0.90 1',
    'hand': '0.95 0.55 0.10 1',
    'support': '0.15 0.70 0.30 1',
    'human_store': '0.55 0.55 0.55 1',
    'slot': '0.10 0.10 0.10 1',
}


def load_layout(scene: dict) -> dict | None:
    import yaml

    return yaml.safe_load((ROOT / scene['layout']).read_text()) if scene.get('layout') else None


def _add_zone_markers(world, layout: dict, top: float) -> None:
    """Tape outlines for P/H/U zones and a small cross at each S slot (visual only, flush with the table); zones with
    `marker: false` (U_cup, a part of U) have none."""
    t, h = 0.008, 0.0006  # tape width, half thickness
    for name, z in layout['zones'].items():
        if not z.get('marker', True):
            continue
        x, y = z['xy']
        rgba = MARKER_RGBA[z['kind']]
        if z['kind'] == 'slot':
            for i, size in enumerate(([0.015, 0.003, h], [0.003, 0.015, h])):
                _sub(
                    world,
                    'geom',
                    name=f'marker_{name}_{i}',
                    type='box',
                    size=size,
                    pos=[x, y, top + h],
                    rgba=rgba,
                    contype='0',
                    conaffinity='0',
                )
            continue
        sx, sy = np.broadcast_to(z.get('size', layout['marker_size']), 2) / 2
        for i, (dx, dy, hx, hy) in enumerate(
            ((0, sy, sx, t / 2), (0, -sy, sx, t / 2), (sx, 0, t / 2, sy), (-sx, 0, t / 2, sy))
        ):
            _sub(
                world,
                'geom',
                name=f'marker_{name}_{i}',
                type='box',
                size=[hx, hy, h],
                pos=[x + dx, y + dy, top + h],
                rgba=rgba,
                contype='0',
                conaffinity='0',
            )


def _add_decor(world, decor: list, palette: dict, top: float) -> None:
    """Static scene furniture (v6: trays, open boxes, a baking sheet), physical so objects rest on it. `xy` is the
    footprint centre on the table (x, y); `open_box` = bottom + 4 walls (half: outer half size x / y, height, wall; `open`: walls left out)."""
    for d in decor:
        rgba = resolve_color(d['color'], palette)
        x, y = d['xy']
        if d['type'] == 'open_box':
            (hx, hy), h, w = d['half'], float(d['height']), float(d['wall'])
            parts = [
                ([hx, hy, w / 2], [x, y, top + w / 2]),
                ([hx, w / 2, h / 2], [x, y + hy - w / 2, top + h / 2]),
                ([hx, w / 2, h / 2], [x, y - hy + w / 2, top + h / 2]),
                ([w / 2, hy, h / 2], [x + hx - w / 2, y, top + h / 2]),
                ([w / 2, hy, h / 2], [x - hx + w / 2, y, top + h / 2]),
            ]
        else:
            parts = [(d['size'], [x, y, top + float(d['size'][-1])])]
        # 62/QĐ-DL: `open` lists walls left out (part index kept in the geom name: 1 = +y, 2 = -y, 3 = +x, 4 = -x)
        skip = {'+y': 1, '-y': 2, '+x': 3, '-x': 4}
        drop = {skip[o] for o in d.get('open', ())} if d['type'] == 'open_box' else set()
        for i, (size, pos) in enumerate(parts):
            if i in drop:
                continue
            _sub(
                world,
                'geom',
                name=f"decor_{d['name']}_{i}",
                type='box',
                size=size,
                pos=pos,
                rgba=rgba,
                contype='1',
                conaffinity='1',
                friction=d.get('friction', '1.0 0.01 0.001'),
            )


def human_mesh_name(segment: str, variant: str | None = None) -> str:
    return f'human_{segment}' + (f'_{variant}' if variant else '')


def _table_texture(vis: dict) -> Path:
    """PNG of the randomized table top: its colour, a share `table_grain` of texels 18 % darker, drawn from
    `table_grain_seed` (MuJoCo's builtin `random` mark is not seeded: the same XML compiled twice gave other marks, so
    the two episodes of a pair differed). Cached by content under outputs/.cache/visual_textures."""
    key = hashlib.sha256(
        json.dumps([vis['table_rgb'], vis['table_grain'], vis['table_grain_seed']]).encode()
    ).hexdigest()[:16]
    path = ROOT / 'outputs/.cache/visual_textures' / f'table_{key}.png'
    if not path.exists():
        from PIL import Image

        rng = np.random.default_rng(int(vis['table_grain_seed']))
        img = np.tile(np.asarray(vis['table_rgb'], float), (256, 256, 1))
        img[rng.random((256, 256)) < float(vis['table_grain'])] *= 0.82
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f'.{os.getpid()}.png')
        Image.fromarray((img * 255).round().astype(np.uint8)).save(tmp)
        os.replace(tmp, path)
    return path


def build_scene_xml(scene: dict) -> str:
    """Return MJCF text. `scene` is the scenario `scene` section merged with its base file."""
    palette = scene['palette']
    tree = ET.parse(ROOT / scene['base_model'])
    root = tree.getroot()
    root.find('compiler').set('meshdir', str(ROOT / 'assets/meshes'))
    world = root.find('worldbody')
    for name in ('cube', 'receiver'):
        body = world.find(f"body[@name='{name}']")
        if body is not None:
            world.remove(body)
    for cam in world.findall('camera'):
        world.remove(cam)
    option = root.find('option')
    servo = scene.get('robot_servo')
    if servo:
        for act in root.find('actuator'):
            if act.get('name') != 'gripper':
                act.set('kp', str(servo['kp']))
                act.set('kv', str(servo['kv']))
    grip_force = scene.get('gripper_force_limit_n')
    if grip_force:
        # the held object is fixed by the assisted-grasp weld; the closing fingers only press into it, at the actuator's
        # force limit (40 N): a lower limit keeps the fingers on the surface (scene option, v7 tasks)
        for act in root.find('actuator'):
            if act.get('name') == 'gripper':
                act.set('forcerange', f'{-float(grip_force)} {float(grip_force)}')
    equality = root.find('equality')
    for weld in equality.findall('weld'):
        equality.remove(weld)
    top = float(scene['table_top_z'])
    # Multi-point convex contacts: flat finger pads on curved objects otherwise get a single
    # contact point and objects spin out of the grasp.
    flag = option.find('flag') if option.find('flag') is not None else ET.SubElement(option, 'flag')
    flag.set('multiccd', 'enable')

    # Task objects: free bodies, physical, graspable. Pose set by the scenario at reset.
    for i, (key, obj) in enumerate(scene.get('objects', {}).items()):
        body = _sub(world, 'body', name=key, pos=[0.1 * i, 0.45, top + object_half_height(obj) + 0.002])
        _sub(body, 'freejoint', name=f'{key}_free')
        geoms = object_geoms(key, obj)
        n_mass = sum(1 for g in geoms if g.get('mass') is None)  # massless helper geoms keep the others' shares
        for g in geoms:
            attrs = dict(
                mass=str(obj.get('mass', 0.06) / n_mass),
                rgba=resolve_color(obj['color'], palette),
                contype='2',
                conaffinity='3',
                friction=obj.get('friction', '2.0 0.01 0.001'),
                condim=str(obj.get('condim', 4)),
            )
            attrs.update(g)
            _sub(body, 'geom', **attrs)

    # Human: the HY-Motion wooden mannequin as rigid, visual-only mocap segments (posed every tick by
    # HumanBody) plus invisible capsule/sphere proxies for the human-robot distance and contact checks.
    # Mocap bodies never push the robot physically.
    human = scene['human']
    model = ROOT / human.get('model', 'assets/human/skeleton.json')
    skel = json.loads(model.read_text())
    asset = root.find('asset')
    _sub(asset, 'texture', name='human_wood', type='2d', file=str(model.parent / skel['texture']))
    _sub(asset, 'material', name='human_wood', texture='human_wood', specular='0.15', shininess='0.2')
    if human.get('model_version') in ('v3', 'v4'):
        # 06/TTr-DL: articulated 22-joint human with collision capsules and a connected skin (sim/human_v3.py)
        add_human_v3(root, world, asset, human, skel, list(scene.get('objects', {})))
        if human.get('model_version') == 'v4':
            from intent_policy.sim.human_physics import articulate_human

            articulate_human(root, world, human)
    for seg, info in [] if human.get('model_version') in ('v3', 'v4') else skel['segments'].items():
        # hands come in shape variants (relaxed / point / grasp); the scenario switches the geom's mesh at runtime
        for variant, f in info.get('variants', {None: info['mesh']}).items():
            _sub(asset, 'mesh', name=human_mesh_name(seg, variant), file=str(model.parent / f), inertia='shell')
        default = next((k for k, f in info.get('variants', {}).items() if f == info['mesh']), None)
        body = _sub(world, 'body', name=f'human_seg_{seg}', mocap='true', pos=[2.0, 0.0, 0.0])
        _sub(
            body,
            'geom',
            name=f'human_seg_{seg}_mesh',
            type='mesh',
            mesh=human_mesh_name(seg, default),
            material='human_wood',
            contype='0',
            conaffinity='0',
        )
        if human.get('hand_mesh_mode') == 'compiled_variants':
            for variant in info.get('variants', {}):
                if variant != default:
                    _sub(
                        body,
                        'geom',
                        name=f'human_seg_{seg}_variant_{variant}',
                        type='mesh',
                        mesh=human_mesh_name(seg, variant),
                        material='human_wood',
                        rgba='1 1 1 0',
                        contype='0',
                        conaffinity='0',
                    )
        if seg == 'head' and human.get('face_markers'):
            # optional eyes + nose so the head orientation (gaze) reads in the images; the mannequin face is blank.
            # Positions in the head segment frame (neck pivot, T-pose axes: face towards -X, left = -Y).
            for name, gtype, size, pos, rgba in (
                ('eye_l', 'sphere', [0.012], [-0.099, -0.032, 0.150], '0.08 0.05 0.03 1'),
                ('eye_r', 'sphere', [0.012], [-0.099, 0.032, 0.150], '0.08 0.05 0.03 1'),
                ('nose', 'sphere', [0.016], [-0.108, 0.0, 0.118], '0.62 0.42 0.28 1'),
            ):
                _sub(
                    body,
                    'geom',
                    name=f'human_face_{name}',
                    type=gtype,
                    size=size,
                    pos=pos,
                    rgba=rgba,
                    contype='0',
                    conaffinity='0',
                )
    if human.get('continuous_skin', False) and human.get('model_version') not in ('v3', 'v4'):
        add_continuous_human_skin(root, model.parent)
    J, S = skel['joints'], human.get('active_arm', 'r').upper()
    length = lambda a, b: float(np.linalg.norm(np.subtract(J[b], J[a])))
    radius, hidden = human['proxy_radius'], '0 0 0 0'
    for name, gtype, size in (
        ('hand', 'sphere', [radius['palm']]),
        ('forearm', 'capsule', [radius['forearm'], length(f'{S}_Elbow', f'{S}_Wrist') / 2]),
        ('upperarm', 'capsule', [radius['upperarm'], length(f'{S}_Shoulder', f'{S}_Elbow') / 2]),
        ('torso', 'capsule', [radius['torso'], length('Spine1', 'Neck') / 2]),
        ('head', 'sphere', [radius['head']]),
    ):
        body = _sub(world, 'body', name=f'human_{name}', mocap='true', pos=human['hand_rest'])
        _sub(
            body,
            'geom',
            name='human_palm' if name == 'hand' else f'human_{name}_geom',
            type=gtype,
            size=size,
            rgba=hidden,
            contype='0',
            conaffinity='0',
        )
        if name == 'hand' and human.get('palm_support'):
            # off at build time; the handover scenario sets conaffinity to the objects' contype (2) while the palm waits
            _sub(
                body,
                'geom',
                name='human_palm_support',
                type='box',
                size=human['palm_support']['half_size'],
                pos=human['palm_support']['pos'],
                rgba=hidden,
                contype='0',
                conaffinity='0',
                friction='1.0 0.01 0.001',
            )
    # Invisible anchor used to weld an object to the human hand (human grasp/hold).
    if human.get('model_version') == 'v4':
        wrist = root.find(f".//body[@name='human_seg_{S}_Wrist']")
        palm = np.asarray(skel['palm'][S.lower()]) - np.asarray(J[f'{S}_Wrist'])
        _sub(wrist, 'body', name='human_grasp_anchor', pos=palm)
    else:
        _sub(world, 'body', name='human_grasp_anchor', mocap='true', pos=human['hand_rest'])
    for key in scene.get('objects', {}):
        _sub(
            equality,
            'weld',
            name=weld_name(key),
            body1='human_grasp_anchor',
            body2=key,
            active='false',
            relpose='0 0 0 1 0 0 0',
            solref='0.01 1',
        )
        # Assisted robot grasp (see ManipulationEnv): activated only on two-finger contact.
        _sub(
            equality,
            'weld',
            name=robot_weld_name(key),
            body1=GRIPPER_BODY,
            body2=key,
            active='false',
            relpose='0 0 0 1 0 0 0',
            solref='0.005 1',
            solimp='0.95 0.99 0.001',
        )

    # `visual` (v11, 01/KH-DL step 1c): per-episode visual randomization (sim/visual_randomization.py): light scale /
    # tilt, ambient, table and floor colour, table grain, sky gradient, world camera offsets. Visual attributes only.
    vis = scene.get('visual') or {}
    for name, cam in scene['cameras'].items():
        old_parent = root.find(f".//camera[@name='{name}']/..")  # e.g. the asset's wrist camera
        if old_parent is not None:
            old_parent.remove(old_parent.find(f"camera[@name='{name}']"))
        # world camera by default; `body:` mounts it on a robot body (pos/target/up in that body's frame)
        parent = world if 'body' not in cam else root.find(f".//body[@name='{cam['body']}']")
        off = (vis.get('camera_offsets') or {}).get(name) if 'body' not in cam else None
        pos = np.asarray(cam['pos'], float) + (np.asarray(off['pos'], float) if off else 0.0)
        target = np.asarray(cam['target'], float) + (np.asarray(off['target'], float) if off else 0.0)
        _sub(
            parent,
            'camera',
            name=name,
            pos=pos.tolist() if off else cam['pos'],
            xyaxes=look_at_xyaxes(
                pos.tolist() if off else cam['pos'],
                target.tolist() if off else cam['target'],
                cam.get('up', (0.0, 0.0, 1.0)),
            ),
            fovy=str(cam['fovy']),
        )
    # Lighting (config): soft lights without shadows, as in the LIBERO scenes used by LeRobot.
    for light in world.findall('light'):
        world.remove(light)
    for name, light in scene.get('lights', {}).items():
        light = dict(light)
        if vis:
            light['diffuse'] = (np.asarray(light['diffuse'], float) * vis['light_scale']).round(4).tolist()
            d = np.asarray(light['dir'], float)
            light['dir'] = (d + np.r_[vis['light_tilt'], 0.0] * np.linalg.norm(d)).round(4).tolist()
        _sub(world, 'light', name=name, **{k: str(v).lower() if isinstance(v, bool) else v for k, v in light.items()})
    if 'headlight' in scene:
        visual = root.find('visual') if root.find('visual') is not None else ET.SubElement(root, 'visual')
        head = dict(scene['headlight'])
        if vis:
            head['ambient'] = (np.asarray(head['ambient'], float) * vis['ambient_scale']).round(4).tolist()
        _sub(visual, 'headlight', **head)
    if vis:
        asset = root.find('asset')
        _sub(
            asset,
            'texture',
            name='dr_sky',
            type='skybox',
            builtin='gradient',
            rgb1=vis['sky_rgb1'],
            rgb2=vis['sky_rgb2'],
            width='64',
            height='64',
        )
        _sub(asset, 'texture', name='dr_table', type='2d', file=str(_table_texture(vis)))
        _sub(asset, 'material', name='dr_table', texture='dr_table', texrepeat='4 4', specular='0.1', shininess='0.1')
        floor = world.find("geom[@name='floor']")
        floor.set('rgba', _fmt([*vis['floor_rgb'], 1.0]))
    # Table extents from the layout, floor at `floor_z` and visual-only table legs down to it.
    floor_z = float(scene.get('floor_z', 0.0))
    world.find("geom[@name='floor']").set('pos', _fmt([0.0, 0.0, floor_z]))
    table = world.find("geom[@name='table']")
    leg_rgba = table.get('rgba')
    if vis:  # the randomized table top: its texture carries the colour (an explicit
        table.set('material', 'dr_table')  #   geom rgba would override the material), legs in that colour
        table.attrib.pop('rgba', None)
        leg_rgba = _fmt([*vis['table_rgb'], 1.0])
    tpos, tsize = np.fromstring(table.get('pos'), sep=' '), np.fromstring(table.get('size'), sep=' ')
    layout = load_layout(scene)
    if layout:
        (x0, x1), (y0, y1) = layout['table']['x'], layout['table']['y']
        tpos[:2], tsize[:2] = [(x0 + x1) / 2, (y0 + y1) / 2], [(x1 - x0) / 2, (y1 - y0) / 2]
        table.set('pos', _fmt(tpos))
        table.set('size', _fmt(tsize))
        if scene.get('zone_markers', True):  # v6 scenes: real trays / boxes instead of tape
            _add_zone_markers(world, layout, top)
    _add_decor(world, scene.get('decor', []), palette, top)
    for mk in scene.get('visual_marks', []) or []:
        # v11 C2 (49/QĐ-DL): flat visual-only marks (dirt), `z` = their centre above the table top; no collision and
        # not named decor_*, so no gate pair
        _sub(
            world,
            'geom',
            name=f"mark_{mk['name']}",
            type='box',
            size=mk['size'],
            pos=[*mk['xy'], top + float(mk['z'])],
            rgba=resolve_color(mk['color'], palette),
            contype='0',
            conaffinity='0',
        )
    under = tpos[2] - tsize[2]
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        _sub(
            world,
            'geom',
            name=f'table_leg_{i}',
            type='box',
            size=[0.025, 0.025, (under - floor_z) / 2],
            pos=[tpos[0] + sx * (tsize[0] - 0.05), tpos[1] + sy * (tsize[1] - 0.05), (under + floor_z) / 2],
            rgba=leg_rgba,
            contype='0',
            conaffinity='0',
        )
    ET.indent(tree, space='  ')
    return ET.tostring(root, encoding='unicode')


def add_continuous_human_skin(root, asset_dir):
    """Attach original connected skin; keep rigid audit meshes invisible."""
    asset = root.find('asset')
    if asset.find("skin[@name='human_surface']") is None:
        asset.append(ET.parse(Path(asset_dir) / 'surface_skin.xml').getroot())
    for g in root.findall('./worldbody/body/geom'):
        if g.get('name', '').startswith('human_seg_'):
            g.set('group', '5')


# bone radii of the v3 collision capsules [m] by the joint the bone starts at (child bones share it)
V3_RADIUS = {
    'Pelvis': 0.10,
    'L_Hip': 0.075,
    'R_Hip': 0.075,
    'L_Knee': 0.055,
    'R_Knee': 0.055,
    'L_Ankle': 0.04,
    'R_Ankle': 0.04,
    'Spine1': 0.11,
    'Spine2': 0.115,
    'Spine3': 0.10,
    'Neck': 0.05,
    'L_Collar': 0.06,
    'R_Collar': 0.06,
    'L_Shoulder': 0.045,
    'R_Shoulder': 0.045,
    'L_Elbow': 0.038,
    'R_Elbow': 0.038,
}
V3_HEAD_RADIUS = 0.10
# the trunk as boxes (asset axes: x = depth, y = width), not round capsules: a hanging forearm 20 cm from the spine
# must clear a chest that is 30 cm wide but 18 cm deep (self-check overlap 22 mm with capsules, 14/11)
V3_TRUNK_BOX = {'Spine1': (0.075, 0.13), 'Spine2': (0.08, 0.15), 'Spine3': (0.075, 0.165)}  # half depth / half width


def add_human_v3(root, world, asset, human: dict, old_skel: dict, objects: list) -> None:
    """22 mocap bodies (one per SMPL-H body joint), capsule collision geoms along the bones, the hand mesh variants on
    the wrist bodies and the connected skin. Hands collide with all task objects."""
    v3 = json.loads((ROOT / 'assets/human_v3/skeleton_v3.json').read_text())
    names, parents, J = v3['names'], v3['parents'], np.asarray(v3['joints'], float)
    children = {i: [c for c in range(len(names)) if parents[c] == i] for i in range(len(names))}
    coll = dict(contype='1', conaffinity='1', friction='1.0 0.01 0.001', condim='3')
    hidden = '0 0 0 0'
    for i in range(v3['body_joints']):
        n = names[i]
        body = _sub(world, 'body', name=f'human_seg_{n}', mocap='true', pos=[2.0 + 0.1 * i, 0.0, 1.0])
        if n == 'Head':
            _sub(
                body,
                'geom',
                name=f'human_v3_{n}_sphere',
                type='sphere',
                size=[V3_HEAD_RADIUS],
                pos=[0.0, 0.0, 0.07],
                rgba=hidden,
                **coll,
            )
            continue
        for c in children[i]:
            if c >= v3['body_joints'] and names[c] not in ('L_Index1', 'R_Index1'):
                continue  # fingers: hand meshes
            r = V3_RADIUS.get(n, 0.04)
            if n in ('L_Wrist', 'R_Wrist'):
                continue  # the hand mesh collides
            bone = J[c] - J[i]
            if n in V3_TRUNK_BOX and names[c] in ('Spine2', 'Spine3', 'Neck'):
                hx, hy = V3_TRUNK_BOX[n]
                # axes fixed to the asset frame (x depth, y width, z up): the spine bones are within a few degrees of +z
                _sub(
                    body,
                    'geom',
                    name=f'human_v3_{n}_{names[c]}',
                    type='box',
                    size=[hx, hy, abs(bone[2]) / 2 + 0.01],
                    pos=bone / 2,
                    rgba=hidden,
                    **coll,
                )
                continue
            fromto = [0.0, 0.0, 0.0, *bone]
            _sub(
                body,
                'geom',
                name=f'human_v3_{n}_{names[c]}',
                type='capsule',
                size=[r],
                fromto=fromto,
                rgba=hidden,
                **coll,
            )
        if n in ('L_Wrist', 'R_Wrist'):
            s = n[0].lower()
            info = old_skel['segments'][f'{s}_hand']
            for variant, f in info['variants'].items():
                _sub(
                    asset,
                    'mesh',
                    name=human_mesh_name(f'{s}_hand', variant),
                    file=str(ROOT / 'assets/human' / f),
                    inertia='shell',
                )
                # visual only: a mesh collides by its convex hull, which for a curled hand is ~7 cm thick
                _sub(
                    body,
                    'geom',
                    name=f'human_hand_{s}_{variant}',
                    type='mesh',
                    mesh=human_mesh_name(f'{s}_hand', variant),
                    material='human_wood',
                    rgba='1 1 1 ' + ('1' if variant == 'relaxed' else '0'),
                    contype='0',
                    conaffinity='0',
                )
            # hand collision: palm sphere at the palm centre and a finger capsule towards the middle fingertip
            palm = np.asarray(old_skel['palm'][s], float) - J[i]
            tip = J[names.index(f'{n[0]}_Middle3')] - J[i]
            _sub(body, 'geom', name=f'human_v3_{n}_palm', type='sphere', size=[0.03], pos=palm, rgba=hidden, **coll)
            _sub(
                body,
                'geom',
                name=f'human_v3_{n}_fingers',
                type='capsule',
                size=[0.015],
                fromto=[*palm, *tip],
                rgba=hidden,
                **coll,
            )
    skin = ET.parse(ROOT / 'assets/human_v3/skin_body.xml').getroot()
    asset.append(skin)
