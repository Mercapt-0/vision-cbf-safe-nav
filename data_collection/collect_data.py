#!/usr/bin/env python3
# =============================================================
# FILE: collect_data_diverse.py
#
# CHANGES FROM ORIGINAL:
#   1. AUTOPILOT MODE — no manual driving needed
#   2. WEATHER CYCLING — changes weather every 500 frames
#   3. WALKER SPAWNING — adds pedestrians to the scene
#   4. RESPAWN — ego vehicle respawns at new location every 1000 frames
#
# IMPORTANT UPDATE IN THIS VERSION:
#   semantic/ is saved using the older project/raw label IDs
#   expected by the segmentation training code.
#
# PROJECT / TRAINING-COMPATIBLE LABEL SPACE:
#   0  -> unlabeled
#   1  -> building
#   3  -> wall/fence/barrier
#   4  -> pedestrian/rider
#   5  -> pole/sign/light
#   6  -> road
#   7  -> sidewalk
#   8  -> vegetation/terrain
#   9  -> vehicle
#   10 -> sky
#
# HOW TO USE:
#   Run once per town. Change CURRENT_TOWN and START_INDEX each run.
#
#   TRAINING (15K frames):
#     Run 1: CURRENT_TOWN='Town01', START_INDEX=0,     TARGET_FRAMES=3000
#     Run 2: CURRENT_TOWN='Town03', START_INDEX=3000,  TARGET_FRAMES=3000
#     Run 3: CURRENT_TOWN='Town04', START_INDEX=6000,  TARGET_FRAMES=3000
#     Run 4: CURRENT_TOWN='Town05', START_INDEX=9000,  TARGET_FRAMES=3000
#     Run 5: CURRENT_TOWN='Town07', START_INDEX=12000, TARGET_FRAMES=3000
#
#   VALIDATION (3K frames):
#     Run 6: CURRENT_TOWN='Town02', START_INDEX=0,      TARGET_FRAMES=1500, RUN_MODE='val'
#     Run 7: CURRENT_TOWN='Town10HD', START_INDEX=1500, TARGET_FRAMES=1500, RUN_MODE='val'
# =============================================================

import carla
import numpy as np
import cv2
import time
import random
import queue
from pathlib import Path

import pygame
from pygame.locals import K_ESCAPE, K_SPACE, K_a, K_d, K_q, K_r, K_s, K_w

# ── CONFIG ────────────────────────────────────────────────────
HOME_DIR     = Path.home()
OUTPUT_DIR   = HOME_DIR / "Desktop" / "Vision_CBF" / "carla_dataset"
IMG_W        = 640
IMG_H        = 480
FOV          = 90

CARLA_HOST   = 'localhost'
CARLA_PORT   = 2000

# ── CHANGE THESE EACH RUN ──
RUN_MODE      = 'train'
CURRENT_TOWN  = 'Town01'
TARGET_FRAMES = 500   # 3000 ideally
START_INDEX   = 0

# ── AUTOPILOT MODE ──
USE_AUTOPILOT = False   # True = automatic driving, False = manual (WASD)

# Traffic settings
TM_PORT           = 8000
NUM_NPC_VEHICLES  = 40
NUM_WALKERS       = 0
NPC_SEED          = 42

# ── WEATHER CYCLING ──
WEATHER_CHANGE_INTERVAL = 500

WEATHER_PRESETS = [
    carla.WeatherParameters.ClearNoon,
    carla.WeatherParameters.CloudyNoon,
    carla.WeatherParameters.WetNoon,
    carla.WeatherParameters.SoftRainNoon,
    carla.WeatherParameters.ClearSunset,
    carla.WeatherParameters.CloudySunset,
    carla.WeatherParameters.HardRainNoon,
    carla.WeatherParameters.WetCloudySunset,
]

WEATHER_NAMES = [
    "ClearNoon", "CloudyNoon", "WetNoon", "SoftRainNoon",
    "ClearSunset", "CloudySunset", "HardRainNoon", "WetCloudySunset",
]

# ── RESPAWN every N frames for route diversity ──
RESPAWN_INTERVAL = 1000

# Display settings
WINDOW_TITLE      = "CARLA Diverse Dataset Collector"
FPS_LIMIT         = 30
SAVE_EVERY_N_TICK = 1
START_RECORDING   = True if USE_AUTOPILOT else False

# Depth settings
DEPTH_PREVIEW_MAX_METERS = 80.0

# Stability
POST_DESTROY_SLEEP_SEC = 0.75
POST_LOAD_SLEEP_SEC = 2.0

# =============================================================
# PROJECT / TRAINING-COMPATIBLE LABEL MAPPING
#
# IMPORTANT:
# semantic/ must store the older project/raw IDs because the
# segmentation training code expects masks with these IDs and then
# applies LABEL_MAP = {0:0, 1:1, 3:2, 5:3, 6:4, 7:5, 8:6, 9:7, 10:8}
#
# So semantic/ should contain:
#   0  -> unlabeled
#   1  -> building
#   3  -> wall/fence/barrier
#   4  -> pedestrian/rider  (mapped to 0)
#   5  -> pole/sign/light
#   6  -> road
#   7  -> sidewalk
#   8  -> vegetation/terrain
#   9  -> vehicle
#   10 -> sky
# =============================================================

CARLA_TO_PROJECT = {
    0:  0,   # unlabeled
    1:  6,   # road
    2:  7,   # sidewalk
    3:  1,   # building
    4:  3,   # wall
    5:  3,   # fence
    6:  5,   # pole
    7:  5,   # traffic light
    8:  5,   # traffic sign
    9:  8,   # vegetation
    10: 8,   # terrain
    11: 10,  # sky
    12: 0,   # pedestrian
    13: 0,   # rider
    14: 9,   # car
    15: 9,   # truck
    16: 9,   # bus
    17: 9,   # train
    18: 9,   # motorcycle
    19: 9,   # bicycle
    20: 3,   # static
    21: 3,   # dynamic
    22: 3,   # other
    23: 0,   # water
    24: 6,   # road line -> road
    25: 0,   # ground
    26: 3,   # bridge
    27: 0,   # rail track
    28: 3,   # guard rail
}

PROJECT_CLASS_COLORS = {
    0:  (0, 0, 0),
    1:  (70, 70, 70),
    3:  (102, 102, 156),
    4:  (60, 20, 220),
    5:  (153, 153, 153),
    6:  (255, 0, 0),
    7:  (0, 255, 255),
    8:  (35, 142, 107),
    9:  (0, 0, 255),
    10: (180, 130, 70),
}

CARLA_RAW_COLORS = {
    0:  (0, 0, 0),
    1:  (255, 0, 0),
    2:  (0, 255, 255),
    3:  (70, 70, 70),
    4:  (102, 102, 156),
    5:  (190, 153, 153),
    6:  (153, 153, 153),
    7:  (30, 170, 250),
    8:  (0, 220, 220),
    9:  (35, 142, 107),
    10: (152, 251, 152),
    11: (180, 130, 70),
    12: (60, 20, 220),
    13: (255, 0, 255),
    14: (0, 0, 255),
    15: (0, 0, 255),
    16: (0, 0, 255),
    17: (0, 0, 255),
    18: (180, 0, 255),
    19: (255, 0, 180),
    20: (160, 190, 110),
    21: (50, 120, 170),
    22: (80, 90, 55),
    23: (150, 60, 45),
    24: (50, 234, 157),
    25: (81, 0, 81),
    26: (100, 100, 150),
    27: (140, 150, 230),
    28: (180, 165, 180),
}


def get_carla_semantic_ids(carla_img):
    raw = np.frombuffer(carla_img.raw_data, dtype=np.uint8).reshape(IMG_H, IMG_W, 4)
    return raw[:, :, 2].copy()


def map_semantic_to_project(carla_img):
    """
    Map raw CARLA semantic labels into the older project/raw IDs
    expected by the segmentation training code.
    """
    carla_ids = get_carla_semantic_ids(carla_img)

    project_ids = np.zeros_like(carla_ids, dtype=np.uint8)
    for carla_id, project_id in CARLA_TO_PROJECT.items():
        project_ids[carla_ids == carla_id] = project_id

    return project_ids


def colorize_carla_raw(carla_ids):
    color = np.zeros((carla_ids.shape[0], carla_ids.shape[1], 3), dtype=np.uint8)
    for class_id, bgr in CARLA_RAW_COLORS.items():
        color[carla_ids == class_id] = bgr
    return color


def colorize_project(project_ids):
    color = np.zeros((project_ids.shape[0], project_ids.shape[1], 3), dtype=np.uint8)
    for class_id, bgr in PROJECT_CLASS_COLORS.items():
        color[project_ids == class_id] = bgr
    return color


def decode_depth(carla_img):
    raw = np.frombuffer(carla_img.raw_data, dtype=np.uint8).reshape(IMG_H, IMG_W, 4)
    r = raw[:, :, 2].astype(np.float32)
    g = raw[:, :, 1].astype(np.float32)
    b = raw[:, :, 0].astype(np.float32)
    depth = (r + g * 256.0 + b * 65536.0) / (256.0**3 - 1) * 1000.0
    return depth.astype(np.float32)


def depth_to_preview(depth_m, max_m=DEPTH_PREVIEW_MAX_METERS):
    clipped = np.clip(depth_m, 0.0, max_m)
    norm = (clipped / max_m * 255.0).astype(np.uint8)
    inv = 255 - norm
    return cv2.applyColorMap(inv, cv2.COLORMAP_TURBO)


def get_vehicle_blueprints(world):
    blueprints = world.get_blueprint_library().filter('vehicle.*')
    filtered = []
    for bp in blueprints:
        if bp.has_attribute('number_of_wheels'):
            try:
                if int(bp.get_attribute('number_of_wheels').as_int()) == 4:
                    filtered.append(bp)
            except Exception:
                pass
    return filtered


def spawn_npc_vehicles(client, world, spawn_points, ego_spawn_point):
    npc_actor_ids = []
    available_points = []
    for sp in spawn_points:
        same_location = (
            abs(sp.location.x - ego_spawn_point.location.x) < 0.1 and
            abs(sp.location.y - ego_spawn_point.location.y) < 0.1 and
            abs(sp.location.z - ego_spawn_point.location.z) < 0.1
        )
        if not same_location:
            available_points.append(sp)

    random.shuffle(available_points)
    num_to_spawn = min(NUM_NPC_VEHICLES, len(available_points))
    if num_to_spawn == 0:
        return npc_actor_ids

    vehicle_bps = get_vehicle_blueprints(world)
    if not vehicle_bps:
        return npc_actor_ids

    batch = []
    SpawnActor = carla.command.SpawnActor
    for i in range(num_to_spawn):
        bp = random.choice(vehicle_bps)
        if bp.has_attribute('color'):
            color = random.choice(bp.get_attribute('color').recommended_values)
            bp.set_attribute('color', color)
        if bp.has_attribute('driver_id'):
            driver_id = random.choice(bp.get_attribute('driver_id').recommended_values)
            bp.set_attribute('driver_id', driver_id)
        bp.set_attribute('role_name', 'static_npc')
        batch.append(SpawnActor(bp, available_points[i]))

    responses = client.apply_batch_sync(batch, True)
    for response in responses:
        if not response.error:
            npc_actor_ids.append(response.actor_id)

    for actor_id in npc_actor_ids:
        actor = world.get_actor(actor_id)
        if actor is not None:
            try:
                actor.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
            except Exception:
                pass

    print(f"  Spawned {len(npc_actor_ids)} NPC vehicles")
    return npc_actor_ids


def spawn_walkers(client, world):
    """Spawn walking pedestrians into the scene."""
    walker_ids = []
    controller_ids = []

    blueprint_lib = world.get_blueprint_library()
    walker_bps = blueprint_lib.filter('walker.pedestrian.*')
    controller_bp = blueprint_lib.find('controller.ai.walker')

    spawn_points = []
    for _ in range(NUM_WALKERS * 2):
        loc = world.get_random_location_from_navigation()
        if loc is not None:
            spawn_points.append(carla.Transform(loc))

    if not spawn_points:
        print("  No walker spawn points found")
        return walker_ids, controller_ids

    batch = []
    SpawnActor = carla.command.SpawnActor
    for i in range(min(NUM_WALKERS, len(spawn_points))):
        bp = random.choice(walker_bps)
        if bp.has_attribute('is_invincible'):
            bp.set_attribute('is_invincible', 'false')
        batch.append(SpawnActor(bp, spawn_points[i]))

    results = client.apply_batch_sync(batch, True)
    for result in results:
        if not result.error:
            walker_ids.append(result.actor_id)

    batch = []
    for walker_id in walker_ids:
        batch.append(SpawnActor(controller_bp, carla.Transform(), walker_id))

    results = client.apply_batch_sync(batch, True)
    for result in results:
        if not result.error:
            controller_ids.append(result.actor_id)

    world.tick()
    for controller_id in controller_ids:
        controller = world.get_actor(controller_id)
        if controller is not None:
            try:
                target = world.get_random_location_from_navigation()
                if target is not None:
                    controller.start()
                    controller.go_to_location(target)
                    controller.set_max_speed(1.0 + random.random() * 1.5)
            except Exception:
                pass

    print(f"  Spawned {len(walker_ids)} walking pedestrians")
    return walker_ids, controller_ids


def destroy_walkers(client, walker_ids, controller_ids):
    """Clean up walkers and their controllers."""
    for cid in controller_ids:
        try:
            controller = client.get_world().get_actor(cid)
            if controller:
                controller.stop()
        except Exception:
            pass

    all_ids = controller_ids + walker_ids
    if all_ids:
        try:
            batch = [carla.command.DestroyActor(x) for x in all_ids]
            client.apply_batch_sync(batch, True)
        except Exception:
            pass


def get_manual_control(keys, current_control):
    control = current_control
    control.throttle = min(control.throttle + 0.1, 1.0) if keys[K_w] else 0.0
    control.brake = min(control.brake + 0.2, 1.0) if keys[K_s] else 0.0
    if keys[K_a]:
        control.steer = -0.7
    elif keys[K_d]:
        control.steer = 0.7
    else:
        control.steer = 0.0
    control.hand_brake = keys[K_SPACE]
    return control


def carla_image_to_bgr(carla_img):
    raw = np.frombuffer(carla_img.raw_data, dtype=np.uint8)
    array = raw.reshape((IMG_H, IMG_W, 4))
    return array[:, :, :3].copy()


def bgr_to_pygame_surface(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = np.swapaxes(rgb, 0, 1)
    return pygame.surfarray.make_surface(rgb)


def draw_status_overlay(surface, font, town, recording, collected, target_count, run_mode, weather_name):
    lines = [
        f"Mode: {run_mode}  |  Town: {town}  |  Weather: {weather_name}",
        f"Recording: {'ON' if recording else 'OFF'}  |  Saved: {collected}/{target_count}",
        f"Autopilot: {'ON' if USE_AUTOPILOT else 'OFF (WASD)'}",
    ]
    if not USE_AUTOPILOT:
        lines.append("Controls: W/A/S/D drive, Q reverse, SPACE brake, R record, ESC end")
    y = 10
    for line in lines:
        text = font.render(line, True, (255, 255, 255))
        bg = pygame.Surface((text.get_width() + 10, text.get_height() + 4))
        bg.set_alpha(120)
        bg.fill((0, 0, 0))
        surface.blit(bg, (10, y))
        surface.blit(text, (15, y + 2))
        y += text.get_height() + 8


def init_display():
    display = pygame.display.set_mode((IMG_W, IMG_H), pygame.HWSURFACE | pygame.DOUBLEBUF)
    pygame.display.set_caption(WINDOW_TITLE)
    font = pygame.font.Font(None, 24)
    clock = pygame.time.Clock()
    return display, font, clock


def safe_stop_sensor(sensor):
    if sensor is not None:
        try:
            sensor.stop()
        except Exception:
            pass


def safe_destroy_actor(actor):
    if actor is not None:
        try:
            actor.destroy()
        except Exception:
            pass


def cleanup_run(client, world, traffic_manager, sensors, actors_to_destroy, npc_actor_ids, walker_ids, controller_ids):
    for sensor in sensors:
        safe_stop_sensor(sensor)
    time.sleep(POST_DESTROY_SLEEP_SEC)
    for actor in reversed(actors_to_destroy):
        safe_destroy_actor(actor)
    if npc_actor_ids:
        try:
            batch = [carla.command.DestroyActor(x) for x in npc_actor_ids]
            client.apply_batch_sync(batch, True)
        except Exception:
            pass
    destroy_walkers(client, walker_ids, controller_ids)
    try:
        if traffic_manager is not None:
            traffic_manager.set_synchronous_mode(False)
    except Exception:
        pass
    try:
        if world is not None:
            settings = world.get_settings()
            settings.synchronous_mode = False
            settings.fixed_delta_seconds = None
            world.apply_settings(settings)
    except Exception:
        pass


def connect_client():
    print(f'\nConnecting to CARLA at {CARLA_HOST}:{CARLA_PORT}...')
    connected = False
    client = None
    for attempt in range(10):
        try:
            client = carla.Client(CARLA_HOST, CARLA_PORT)
            client.set_timeout(20.0)
            version = client.get_server_version()
            print(f'Connected! CARLA version: {version}')
            connected = True
            break
        except Exception:
            print(f'  Attempt {attempt + 1}/10 failed - retrying...')
            time.sleep(3)
    if not connected:
        raise RuntimeError('Could not connect to CARLA.')
    return client


def collect_one_town(client, town, n_frames, out_dir, start_idx, display, clock, font, run_mode):
    print(f'\nLoading {town}...')
    world = None
    traffic_manager = None
    actors_to_destroy = []
    npc_actor_ids = []
    walker_ids = []
    controller_ids = []
    sensors = []

    try:
        world = client.load_world(town)
        time.sleep(POST_LOAD_SLEEP_SEC)

        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        world.apply_settings(settings)

        traffic_manager = client.get_trafficmanager(TM_PORT)
        traffic_manager.set_synchronous_mode(True)
        traffic_manager.set_random_device_seed(NPC_SEED)
        traffic_manager.set_global_distance_to_leading_vehicle(2.5)

        blueprint_lib = world.get_blueprint_library()
        spawn_points = world.get_map().get_spawn_points()

        if not spawn_points:
            print(f"  No spawn points in {town}.")
            return 0

        vehicle_bp = blueprint_lib.find('vehicle.tesla.model3')
        spawn_pt = random.choice(spawn_points)
        vehicle = world.spawn_actor(vehicle_bp, spawn_pt)
        actors_to_destroy.append(vehicle)
        print(f'  Ego vehicle spawned at {spawn_pt.location}')

        if USE_AUTOPILOT:
            vehicle.set_autopilot(True, TM_PORT)
            traffic_manager.ignore_lights_percentage(vehicle, 0)
            traffic_manager.vehicle_percentage_speed_difference(vehicle, -20)
            print("  Autopilot: ON")

        npc_actor_ids = spawn_npc_vehicles(client, world, spawn_points, spawn_pt)
        walker_ids, controller_ids = spawn_walkers(client, world)

        weather_idx = 0
        world.set_weather(WEATHER_PRESETS[weather_idx])
        current_weather = WEATHER_NAMES[weather_idx]
        print(f"  Weather: {current_weather}")

        cam_transform = carla.Transform(
            carla.Location(x=1.5, z=2.4),
            carla.Rotation(pitch=-5)
        )

        rgb_bp = blueprint_lib.find('sensor.camera.rgb')
        rgb_bp.set_attribute('image_size_x', str(IMG_W))
        rgb_bp.set_attribute('image_size_y', str(IMG_H))
        rgb_bp.set_attribute('fov', str(FOV))
        rgb_cam = world.spawn_actor(rgb_bp, cam_transform, attach_to=vehicle)

        dep_bp = blueprint_lib.find('sensor.camera.depth')
        dep_bp.set_attribute('image_size_x', str(IMG_W))
        dep_bp.set_attribute('image_size_y', str(IMG_H))
        dep_bp.set_attribute('fov', str(FOV))
        dep_cam = world.spawn_actor(dep_bp, cam_transform, attach_to=vehicle)

        sem_bp = blueprint_lib.find('sensor.camera.semantic_segmentation')
        sem_bp.set_attribute('image_size_x', str(IMG_W))
        sem_bp.set_attribute('image_size_y', str(IMG_H))
        sem_bp.set_attribute('fov', str(FOV))
        sem_cam = world.spawn_actor(sem_bp, cam_transform, attach_to=vehicle)

        actors_to_destroy.extend([rgb_cam, dep_cam, sem_cam])
        sensors.extend([rgb_cam, dep_cam, sem_cam])

        rgb_q = queue.Queue()
        dep_q = queue.Queue()
        sem_q = queue.Queue()

        rgb_cam.listen(rgb_q.put)
        dep_cam.listen(dep_q.put)
        sem_cam.listen(sem_q.put)

        control = carla.VehicleControl()
        recording = START_RECORDING
        reverse_toggle_down = False
        record_toggle_down = False
        end_run = False
        tick_counter = 0

        if not USE_AUTOPILOT:
            print("  Manual driving enabled")
            print("  Controls: W/A/S/D drive, Q reverse, SPACE brake, R record, ESC end")
        print(f"  Recording: {'ON' if recording else 'OFF (press R)'}")
        print(f"  Target: {n_frames} frames")

        for _ in range(20):
            world.tick()
            _ = rgb_q.get()
            _ = dep_q.get()
            _ = sem_q.get()

        collected = 0

        while collected < n_frames and not end_run:
            clock.tick(FPS_LIMIT)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    end_run = True
                elif event.type == pygame.KEYDOWN and event.key == K_ESCAPE:
                    end_run = True

            keys = pygame.key.get_pressed()

            if keys[K_r] and not record_toggle_down:
                recording = not recording
                record_toggle_down = True
                print(f"  Recording {'ON' if recording else 'OFF'}")
            elif not keys[K_r]:
                record_toggle_down = False

            if not USE_AUTOPILOT:
                if keys[K_q] and not reverse_toggle_down:
                    control.reverse = not control.reverse
                    control.gear = -1 if control.reverse else 1
                    reverse_toggle_down = True
                elif not keys[K_q]:
                    reverse_toggle_down = False
                control = get_manual_control(keys, control)
                vehicle.apply_control(control)

            world.tick()
            rgb_data = rgb_q.get()
            dep_data = dep_q.get()
            sem_data = sem_q.get()
            tick_counter += 1

            rgb_bgr = carla_image_to_bgr(rgb_data)
            frame_surface = bgr_to_pygame_surface(rgb_bgr)
            display.blit(frame_surface, (0, 0))
            draw_status_overlay(display, font, town, recording, collected, n_frames, run_mode, current_weather)
            pygame.display.flip()

            if recording and collected > 0 and collected % WEATHER_CHANGE_INTERVAL == 0:
                weather_idx = (weather_idx + 1) % len(WEATHER_PRESETS)
                world.set_weather(WEATHER_PRESETS[weather_idx])
                current_weather = WEATHER_NAMES[weather_idx]
                print(f"  Weather changed to: {current_weather}")

            if USE_AUTOPILOT and recording and collected > 0 and collected % RESPAWN_INTERVAL == 0:
                new_spawn = random.choice(spawn_points)
                vehicle.set_transform(new_spawn)
                print(f"  Respawned at new location ({collected} frames so far)")
                for _ in range(10):
                    world.tick()
                    _ = rgb_q.get()
                    _ = dep_q.get()
                    _ = sem_q.get()

            if recording and (tick_counter % SAVE_EVERY_N_TICK == 0):
                frame_idx = start_idx + collected
                stem = f'{frame_idx:05d}'

                cv2.imwrite(str(out_dir / 'rgb' / f'{stem}.png'), rgb_bgr)

                depth_m = decode_depth(dep_data)
                np.save(str(out_dir / 'depth' / f'{stem}.npy'), depth_m.astype(np.float16))
                cv2.imwrite(str(out_dir / 'depth_preview' / f'{stem}.png'), depth_to_preview(depth_m))

                carla_ids = get_carla_semantic_ids(sem_data)
                cv2.imwrite(str(out_dir / 'semantic_raw_carla' / f'{stem}.png'), carla_ids)
                cv2.imwrite(str(out_dir / 'semantic_preview' / f'{stem}.png'), colorize_carla_raw(carla_ids))

                sem_labels = map_semantic_to_project(sem_data)
                cv2.imwrite(str(out_dir / 'semantic' / f'{stem}.png'), sem_labels)

                # Preview of the saved project/raw semantic labels
                cv2.imwrite(str(out_dir / 'semantic_project_preview' / f'{stem}.png'), colorize_project(sem_labels))

                collected += 1
                if collected % 100 == 0 or collected == n_frames:
                    print(f'  [{collected:4d}/{n_frames}] frame {stem} saved  [weather: {current_weather}]')

        print(f"  Done with {town} ({collected} frames saved)")
        return collected

    finally:
        cleanup_run(client, world, traffic_manager, sensors, actors_to_destroy,
                    npc_actor_ids, walker_ids, controller_ids)


def main():
    print('=' * 60)
    print('  CARLA Diverse Dataset Collector')
    print('=' * 60)
    print(f'  RUN_MODE      = {RUN_MODE}')
    print(f'  CURRENT_TOWN  = {CURRENT_TOWN}')
    print(f'  TARGET_FRAMES = {TARGET_FRAMES}')
    print(f'  START_INDEX   = {START_INDEX}')
    print(f'  AUTOPILOT     = {USE_AUTOPILOT}')
    print(f'  WALKERS       = {NUM_WALKERS}')
    print(f'  WEATHERS      = {len(WEATHER_PRESETS)} presets')
    print('  semantic/ now uses project/raw labels expected by training code')

    if RUN_MODE not in ['train', 'val']:
        print("ERROR: RUN_MODE must be 'train' or 'val'")
        return

    split_dir = OUTPUT_DIR / RUN_MODE
    for sub in [
        'rgb',
        'depth',
        'depth_preview',
        'semantic',
        'semantic_raw_carla',
        'semantic_preview',
        'semantic_project_preview',
    ]:
        (split_dir / sub).mkdir(parents=True, exist_ok=True)

    print(f'  Output: {split_dir}')

    pygame.init()
    pygame.font.init()

    try:
        client = connect_client()
        display, font, clock = init_display()

        n = collect_one_town(
            client=client,
            town=CURRENT_TOWN,
            n_frames=TARGET_FRAMES,
            out_dir=split_dir,
            start_idx=START_INDEX,
            display=display,
            clock=clock,
            font=font,
            run_mode=RUN_MODE
        )
        print(f'\nRun complete: {n} frames saved')

    finally:
        pygame.quit()

    print('\n' + '=' * 60)
    print('  COLLECTION COMPLETE')
    print('=' * 60)
    n = len(list((split_dir / 'rgb').iterdir()))
    print(f'  {RUN_MODE}: {n} frames total')
    print(f'  Output: {split_dir}')
    print()
    print('  COLLECTION PLAN:')
    print('  ─────────────────────────────────────────────────────')
    print('  TRAINING (15K total):')
    print("    Run 1: CURRENT_TOWN='Town01', START_INDEX=0,     TARGET_FRAMES=3000")
    print("    Run 2: CURRENT_TOWN='Town03', START_INDEX=3000,  TARGET_FRAMES=3000")
    print("    Run 3: CURRENT_TOWN='Town04', START_INDEX=6000,  TARGET_FRAMES=3000")
    print("    Run 4: CURRENT_TOWN='Town05', START_INDEX=9000,  TARGET_FRAMES=3000")
    print("    Run 5: CURRENT_TOWN='Town07', START_INDEX=12000, TARGET_FRAMES=3000")
    print()
    print('  VALIDATION (3K total):')
    print("    Run 6: CURRENT_TOWN='Town02', RUN_MODE='val', START_INDEX=0,    TARGET_FRAMES=1500")
    print("    Run 7: CURRENT_TOWN='Town10HD', RUN_MODE='val', START_INDEX=1500, TARGET_FRAMES=1500")
    print('  ─────────────────────────────────────────────────────')
    print('=' * 60)


if __name__ == '__main__':
    main()
