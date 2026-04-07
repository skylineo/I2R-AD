"""
Reward Function for Bench2Drive RL (carla-roach Valeo-style)
============================================================

Ports the local carla-roach reward structure into Bench2Drive:
- shaping from `valeo_action.py`
- terminal logic from `terminal/valeo.py`

Bench2Drive keeps route progress as diagnostic info in env.py, but it is no
longer part of the RL reward itself.
"""

from collections import deque
from dataclasses import dataclass
import math
from typing import Dict, Optional, Set, Tuple

import carla
import numpy as np
from srunner.scenariomanager.traffic_events import TrafficEventType


@dataclass
class RewardConfig:
    """Configuration for reward calculation."""

    # carla-roach Valeo reward parameters
    max_speed: float = 6.0
    steer_change_penalty: float = 0.02
    hazard_vehicle_dist: float = 9.5
    hazard_pedestrian_dist: float = 9.5
    traffic_light_dist: float = 18.0
    stop_sign_dist: float = 10.0
    tl_offset_factor: float = 0.8
    route_reference_lookahead: int = 25
    route_membership_lookahead: int = 20
    vehicle_stuck_step: int = 100
    hard_stuck_step: int = 200
    speed_queue_size: int = 10
    stuck_speed_threshold: float = 1.0
    same_direction_heading_threshold_deg: float = 45.0
    rotation_ok_deg: float = 20.0
    rotation_warn_deg: float = 45.0
    rotation_bad_deg: float = 90.0
    recoverable_max_distance: float = 5.0
    bad_off_route_distance: float = 12.0
    route_recoverable_penalty: float = -0.05
    route_bad_penalty: float = -0.30
    route_progress_reward_scale: float = 20.0
    terminal_penalty_collision: float = -20.0
    terminal_penalty_off_route: float = -20.0
    terminal_penalty_red_light: float = -8.0
    terminal_penalty_run_stop: float = -8.0
    eval_mode: bool = False
    eval_time: float = 1200.0

    # Legacy fields kept for compatibility with existing config dumps/helpers.
    position_factor: float = 4.0
    speed_reward_scale: float = 0.05
    action_reward_scale: float = 0.2
    position_reward_scale: float = 0.05
    rotation_reward_scale: float = 0.05
    terminal_penalty: float = -5.0
    progress_reward_scale: float = 100.0
    success_reward: float = 15.0
    corridor_penalty_recoverable: float = -0.05
    corridor_penalty_unrecoverable: float = -0.30
    collision_event_penalty_base: float = 20.0
    collision_event_penalty_progress_scale: float = 20.0
    off_route_event_penalty_base: float = 15.0
    off_route_event_penalty_progress_scale: float = 15.0
    stuck_event_penalty_base: float = 10.0
    stuck_event_penalty_progress_scale: float = 10.0
    wrong_world_event_penalty: float = 50.0
    max_distance_from_route: float = 10.0
    max_stuck_time: float = 10.0
    spawn_grace_steps: int = 10
    soft_stuck_time: float = 2.0
    soft_stuck_penalty_per_step: float = 0.005
    soft_stuck_penalty_cap: float = 0.03
    hard_stuck_time_no_adjacent_lane: float = 6.0
    hard_stuck_time_with_adjacent_lane: float = 9.0
    hard_stuck_terminal_penalty: float = -5.0
    stuck_min_displacement_m: float = 1.0
    stuck_min_progress_delta: float = 0.002


class RewardCalculator:
    """Calculate carla-roach style reward for Bench2Drive."""

    def __init__(self, config: RewardConfig):
        self.config = config
        self._collision_detected = False
        self._lane_invasion_detected = False
        self._last_steer = 0.0
        self._vehicle_stuck_counter = 0
        self._speed_queue = deque(maxlen=max(1, int(config.speed_queue_size)))
        self._last_lat_dist = 0.0
        self._seen_event_keys: Set[Tuple[int, str, str]] = set()

    def reset(self, route_scenario=None):
        """Reset reward state and seed existing scenario events."""
        self._collision_detected = False
        self._lane_invasion_detected = False
        self._last_steer = 0.0
        self._vehicle_stuck_counter = 0
        self._speed_queue.clear()
        self._last_lat_dist = 0.0
        self._seen_event_keys = set()
        self._seed_seen_events(route_scenario)

    def _seed_seen_events(self, route_scenario) -> None:
        for criterion in self._iter_criteria(route_scenario):
            for event in getattr(criterion, "events", []):
                self._seen_event_keys.add(self._event_key(event))

    @staticmethod
    def _iter_criteria(route_scenario):
        get_criteria = getattr(route_scenario, "get_criteria", None)
        if get_criteria is None:
            return []
        try:
            return get_criteria() or []
        except Exception:
            return []

    def _collect_new_events(self, route_scenario):
        new_events = []
        for criterion in self._iter_criteria(route_scenario):
            for event in getattr(criterion, "events", []):
                key = self._event_key(event)
                if key in self._seen_event_keys:
                    continue
                self._seen_event_keys.add(key)
                new_events.append(event)
        return new_events

    @staticmethod
    def _event_key(event) -> Tuple[int, str, str]:
        return (int(event.get_frame()), str(event.get_type()), event.get_message())

    def _select_reference_waypoint(
        self,
        vehicle_location: carla.Location,
        route_waypoints: list,
        lookahead: Optional[int] = None,
    ) -> Optional[carla.Waypoint]:
        """Select a roach-style current route waypoint from the route front."""
        if not route_waypoints:
            return None

        if lookahead is None:
            lookahead = self.config.route_reference_lookahead
        candidate_count = min(len(route_waypoints), int(lookahead))
        candidates = route_waypoints[:candidate_count]
        return min(candidates, key=lambda wp: vehicle_location.distance(wp.transform.location))

    def _same_direction(self, current_wp: carla.Waypoint, route_wp: carla.Waypoint) -> bool:
        heading_diff = abs(
            self._normalize_angle(current_wp.transform.rotation.yaw - route_wp.transform.rotation.yaw)
        )
        return heading_diff <= float(self.config.same_direction_heading_threshold_deg)

    def _is_route_acceptable(self, current_wp: Optional[carla.Waypoint], route_waypoints: list) -> bool:
        if current_wp is None or not route_waypoints:
            return False

        lookahead = max(1, int(self.config.route_membership_lookahead))
        for route_wp in route_waypoints[:lookahead]:
            if route_wp.lane_type != carla.LaneType.Driving:
                continue
            if current_wp.road_id == route_wp.road_id and current_wp.lane_id == route_wp.lane_id:
                return True

            for neighbor in (route_wp.get_left_lane(), route_wp.get_right_lane()):
                if neighbor is None:
                    continue
                if neighbor.lane_type != carla.LaneType.Driving:
                    continue
                if neighbor.road_id != route_wp.road_id:
                    continue
                if not self._same_direction(neighbor, route_wp):
                    continue
                if current_wp.road_id == neighbor.road_id and current_wp.lane_id == neighbor.lane_id:
                    return True

        return False

    def _get_hazard_vehicle_speed(self, vehicle: carla.Vehicle) -> float:
        """Check for hazard vehicles and return desired speed."""
        world = vehicle.get_world()
        ev_transform = vehicle.get_transform()
        ev_location = ev_transform.location
        ev_forward = ev_transform.rotation.get_forward_vector()

        vehicles = world.get_actors().filter("vehicle.*")
        min_desired_speed = self.config.max_speed

        for other in vehicles:
            if other.id == vehicle.id:
                continue

            other_location = other.get_transform().location
            distance = ev_location.distance(other_location)
            if distance > self.config.hazard_vehicle_dist:
                continue

            direction = np.array(
                [other_location.x - ev_location.x, other_location.y - ev_location.y],
                dtype=np.float32,
            )
            forward = np.array([ev_forward.x, ev_forward.y], dtype=np.float32)
            direction_norm = np.linalg.norm(direction)
            if direction_norm < 0.1:
                continue

            direction = direction / direction_norm
            forward = forward / (np.linalg.norm(forward) + 1e-8)

            if np.dot(forward, direction) > 0.5:
                effective_dist = max(0.0, distance - 8.0)
                desired_spd = self.config.max_speed * np.clip(effective_dist / 5.0, 0.0, 1.0)
                min_desired_speed = min(min_desired_speed, desired_spd)

        return float(min_desired_speed)

    def _get_hazard_pedestrian_speed(self, vehicle: carla.Vehicle) -> float:
        """Check for hazard pedestrians and return desired speed."""
        world = vehicle.get_world()
        ev_transform = vehicle.get_transform()
        ev_location = ev_transform.location
        ev_forward = ev_transform.rotation.get_forward_vector()

        walkers = world.get_actors().filter("walker.*")
        min_desired_speed = self.config.max_speed

        for walker in walkers:
            walker_location = walker.get_transform().location
            distance = ev_location.distance(walker_location)
            if distance > self.config.hazard_pedestrian_dist:
                continue

            direction = np.array(
                [walker_location.x - ev_location.x, walker_location.y - ev_location.y],
                dtype=np.float32,
            )
            forward = np.array([ev_forward.x, ev_forward.y], dtype=np.float32)
            direction_norm = np.linalg.norm(direction)
            if direction_norm < 0.1:
                continue

            direction = direction / direction_norm
            forward = forward / (np.linalg.norm(forward) + 1e-8)

            if np.dot(forward, direction) > 0.3:
                effective_dist = max(0.0, distance - 6.0)
                desired_spd = self.config.max_speed * np.clip(effective_dist / 5.0, 0.0, 1.0)
                min_desired_speed = min(min_desired_speed, desired_spd)

        return float(min_desired_speed)

    def _get_traffic_light_speed(self, vehicle: carla.Vehicle) -> Tuple[float, Optional[carla.TrafficLightState]]:
        """Check for traffic lights and return desired speed and current state."""
        world = vehicle.get_world()
        ev_transform = vehicle.get_transform()
        ev_location = ev_transform.location
        ev_forward = ev_transform.rotation.get_forward_vector()

        traffic_lights = world.get_actors().filter("traffic.traffic_light")
        min_desired_speed = self.config.max_speed
        light_state = None

        for tl in traffic_lights:
            tl_location = tl.get_transform().location
            distance = ev_location.distance(tl_location)
            if distance > self.config.traffic_light_dist:
                continue

            direction = np.array(
                [tl_location.x - ev_location.x, tl_location.y - ev_location.y],
                dtype=np.float32,
            )
            forward = np.array([ev_forward.x, ev_forward.y], dtype=np.float32)
            direction_norm = np.linalg.norm(direction)
            if direction_norm < 0.1:
                continue

            direction = direction / direction_norm
            forward = forward / (np.linalg.norm(forward) + 1e-8)

            if np.dot(forward, direction) > 0.7:
                state = tl.state
                light_state = state
                if state in (carla.TrafficLightState.Red, carla.TrafficLightState.Yellow):
                    effective_dist = max(0.0, distance - 5.0)
                    desired_spd = self.config.max_speed * np.clip(effective_dist / 5.0, 0.0, 1.0)
                    min_desired_speed = min(min_desired_speed, desired_spd)

        return float(min_desired_speed), light_state

    def _get_stop_sign_speed(self, vehicle: carla.Vehicle) -> float:
        """Check for stop signs and return desired speed."""
        world = vehicle.get_world()
        ev_transform = vehicle.get_transform()
        ev_location = ev_transform.location
        ev_forward = ev_transform.rotation.get_forward_vector()

        stop_signs = world.get_actors().filter("traffic.stop")
        min_desired_speed = self.config.max_speed

        for ss in stop_signs:
            ss_transform = ss.get_transform()
            if hasattr(ss, "trigger_volume"):
                tv_location = ss.trigger_volume.location
                ss_location = ss_transform.transform(tv_location)
            else:
                ss_location = ss_transform.location

            distance = ev_location.distance(ss_location)
            if distance > self.config.stop_sign_dist:
                continue

            direction = np.array(
                [ss_location.x - ev_location.x, ss_location.y - ev_location.y],
                dtype=np.float32,
            )
            forward = np.array([ev_forward.x, ev_forward.y], dtype=np.float32)
            direction_norm = np.linalg.norm(direction)
            if direction_norm < 0.1:
                continue

            direction = direction / direction_norm
            forward = forward / (np.linalg.norm(forward) + 1e-8)

            if np.dot(forward, direction) > 0.6:
                effective_dist = max(0.0, distance - 5.0)
                desired_spd = self.config.max_speed * np.clip(effective_dist / 5.0, 0.0, 1.0)
                min_desired_speed = min(min_desired_speed, desired_spd)

        return float(min_desired_speed)

    def compute_reward(
        self,
        vehicle: carla.Vehicle,
        route_waypoints: list,
        elapsed_time: float,
        ev_control: carla.VehicleControl = None,
        route_scenario=None,
        scenario_running: bool = True,
        route_complete: bool = False,
    ) -> Tuple[float, bool, Dict]:
        """
        Compute reward for current step using carla-roach Valeo-style reward.

        Returns:
            reward: float
            done: bool
            info: dict with reward components and terminal diagnostics
        """
        del scenario_running
        info: Dict[str, object] = {}

        transform = vehicle.get_transform()
        velocity = vehicle.get_velocity()
        speed = float(np.linalg.norm([velocity.x, velocity.y]))

        if ev_control is None:
            ev_control = vehicle.get_control()

        desired_spd_veh = self._get_hazard_vehicle_speed(vehicle)
        desired_spd_ped = self._get_hazard_pedestrian_speed(vehicle)
        desired_spd_rl, light_state = self._get_traffic_light_speed(vehicle)
        desired_spd_stop = self._get_stop_sign_speed(vehicle)
        desired_speed = min(
            self.config.max_speed,
            desired_spd_veh,
            desired_spd_ped,
            desired_spd_rl,
            desired_spd_stop,
        )

        r_speed = 0.1 * (1.0 - abs(speed - desired_speed) / self.config.max_speed)

        world_map = vehicle.get_world().get_map()
        current_wp = world_map.get_waypoint(
            transform.location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )

        nearest_wp = self._select_reference_waypoint(
            transform.location,
            route_waypoints,
            lookahead=self.config.route_membership_lookahead,
        )
        lateral_distance = 0.0
        route_distance = 0.0
        angle_diff = 0.0
        angle_diff_deg = 0.0
        wrong_world = False
        if nearest_wp is not None:
            wp_transform = nearest_wp.transform
            d_vec = transform.location - wp_transform.location
            np_d_vec = np.array([d_vec.x, d_vec.y], dtype=np.float32)
            wp_unit_forward = wp_transform.rotation.get_forward_vector()
            np_wp_unit_right = np.array([-wp_unit_forward.y, wp_unit_forward.x], dtype=np.float32)
            lateral_distance = float(abs(np.dot(np_wp_unit_right, np_d_vec)))
            route_distance = float(transform.location.distance(wp_transform.location))

            if lateral_distance > 1000.0:
                wrong_world = True

            angle_diff_deg = abs(self._normalize_angle(transform.rotation.yaw - wp_transform.rotation.yaw))
            angle_diff = math.radians(angle_diff_deg)

        route_acceptable = self._is_route_acceptable(current_wp, route_waypoints)
        if route_acceptable:
            route_membership_state = 'acceptable'
            r_position = 0.0
        elif route_distance <= float(self.config.recoverable_max_distance):
            route_membership_state = 'recoverable'
            r_position = float(self.config.route_recoverable_penalty)
        else:
            route_membership_state = 'bad'
            r_position = float(self.config.route_bad_penalty)

        if angle_diff_deg <= float(self.config.rotation_ok_deg):
            r_rotation = 0.0
        elif angle_diff_deg <= float(self.config.rotation_warn_deg):
            r_rotation = -0.02
        elif angle_diff_deg <= float(self.config.rotation_bad_deg):
            r_rotation = -0.10
        else:
            r_rotation = -0.30

        r_action = -self.config.steer_change_penalty if abs(ev_control.steer - self._last_steer) > 0.01 else 0.0
        self._last_steer = ev_control.steer

        self._speed_queue.append(speed)
        mean_speed = float(np.mean(self._speed_queue)) if self._speed_queue else speed
        is_free_road = (
            desired_spd_veh >= self.config.max_speed - 1e-6
            and desired_spd_ped >= self.config.max_speed - 1e-6
            and (light_state is None or light_state == carla.TrafficLightState.Green)
        )
        if is_free_road and mean_speed < self.config.stuck_speed_threshold:
            self._vehicle_stuck_counter += 1
        if mean_speed >= self.config.stuck_speed_threshold:
            self._vehicle_stuck_counter = 0
        soft_stuck_active = self._vehicle_stuck_counter >= self.config.vehicle_stuck_step
        hard_stuck_active = self._vehicle_stuck_counter >= max(
            int(self.config.hard_stuck_step),
            int(self.config.vehicle_stuck_step) + 1,
        )

        r_stuck_soft = 0.0
        if soft_stuck_active and not hard_stuck_active:
            soft_steps = max(1, int(self.config.hard_stuck_step) - int(self.config.vehicle_stuck_step))
            soft_progress = float(self._vehicle_stuck_counter - int(self.config.vehicle_stuck_step)) / float(soft_steps)
            soft_progress = float(np.clip(soft_progress, 0.0, 1.0))
            capped_soft_penalty = min(
                float(self.config.soft_stuck_penalty_cap),
                float(self.config.soft_stuck_penalty_per_step) * float(soft_steps),
            )
            r_stuck_soft = -capped_soft_penalty * soft_progress

        c_vehicle_stuck = hard_stuck_active

        c_lat_dist = bool((current_wp is None and route_distance > float(self.config.recoverable_max_distance))
                          or route_distance > float(self.config.bad_off_route_distance))
        self._last_lat_dist = lateral_distance

        new_events = self._collect_new_events(route_scenario)
        event_names = []
        c_run_rl = False
        c_run_stop = False
        c_blocked = False
        for event in new_events:
            event_type = event.get_type()
            event_names.append(str(event_type).replace("TrafficEventType.", ""))
            if event_type == TrafficEventType.TRAFFIC_LIGHT_INFRACTION:
                c_run_rl = True
            elif event_type == TrafficEventType.STOP_INFRACTION:
                c_run_stop = True
            elif event_type == TrafficEventType.VEHICLE_BLOCKED:
                c_blocked = True

        c_collision = bool(self._collision_detected)
        self._collision_detected = False
        timeout = bool(self.config.eval_mode and elapsed_time > self.config.eval_time)

        done = bool(
            route_complete
            or wrong_world
            or hard_stuck_active
            or c_lat_dist
            or c_run_rl
            or c_collision
            or c_run_stop
            or c_blocked
            or timeout
        )

        r_terminal = 0.0
        r_stuck_terminal = 0.0
        if not route_complete:
            if c_collision:
                r_terminal = float(self.config.terminal_penalty_collision)
            elif c_lat_dist:
                r_terminal = float(self.config.terminal_penalty_off_route)
            elif c_run_rl:
                r_terminal = float(self.config.terminal_penalty_red_light) - speed
            elif c_run_stop:
                r_terminal = float(self.config.terminal_penalty_run_stop) - speed
            elif hard_stuck_active:
                r_stuck_terminal = float(self.config.hard_stuck_terminal_penalty)

        r_success = float(self.config.success_reward) if route_complete else 0.0
        reward = r_speed + r_position + r_rotation + r_action + r_stuck_soft + r_terminal + r_stuck_terminal + r_success

        termination_reasons = []
        if c_collision:
            termination_reasons.append("collision")
        if c_run_rl:
            termination_reasons.append("red_light")
        if c_run_stop:
            termination_reasons.append("run_stop_sign")
        if c_blocked:
            termination_reasons.append("vehicle_blocked")
        if c_lat_dist:
            termination_reasons.append("off_route")
        if hard_stuck_active:
            termination_reasons.append("vehicle_stuck")
        if timeout:
            termination_reasons.append("timeout")
        if wrong_world:
            termination_reasons.append("wrong_world")
        if route_complete:
            termination_reasons.append("route_complete")

        info.update(
            {
                "r_speed": float(r_speed),
                "r_position": float(r_position),
                "r_rotation": float(r_rotation),
                "r_action": float(r_action),
                "r_terminal": float(r_terminal),
                "r_progress": 0.0,
                "r_event": 0.0,
                "r_corridor": 0.0,
                "r_success": float(r_success),
                "r_stuck_soft": float(r_stuck_soft),
                "r_stuck_terminal": float(r_stuck_terminal),
                "speed": float(speed),
                "desired_speed": float(desired_speed),
                "lateral_distance": float(lateral_distance),
                "route_distance": float(route_distance),
                "angle_diff_rad": float(angle_diff),
                "angle_diff_deg": float(angle_diff_deg),
                "route_corridor_threshold": float(self.config.recoverable_max_distance),
                "route_corridor_excess": float(max(0.0, route_distance - float(self.config.recoverable_max_distance))),
                "route_membership_state": route_membership_state,
                "route_acceptable": bool(route_acceptable),
                "mean_speed": float(mean_speed),
                "vehicle_stuck_counter": int(self._vehicle_stuck_counter),
                "soft_stuck_active": bool(soft_stuck_active),
                "hard_stuck_active": bool(hard_stuck_active),
                "is_free_road": bool(is_free_road),
                "light_state": str(light_state).split(".")[-1] if light_state is not None else "None",
                "event_names": event_names,
                "route_complete": bool(route_complete),
                "termination_reasons": termination_reasons,
                "termination": termination_reasons[0] if termination_reasons else None,
                "off_route_candidate": bool(c_lat_dist),
            }
        )

        return float(reward), done, info

    @staticmethod
    def _normalize_angle(angle):
        """Normalize angle to [-180, 180]."""
        while angle > 180:
            angle -= 360
        while angle < -180:
            angle += 360
        return angle

    def on_collision(self, event: carla.CollisionEvent):
        """Collision callback."""
        self._collision_detected = True

    def on_lane_invasion(self, event: carla.LaneInvasionEvent):
        """Lane invasion callback (kept for sensor compatibility)."""
        self._lane_invasion_detected = True
