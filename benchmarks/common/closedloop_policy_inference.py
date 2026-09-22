# Copyright (c) 2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import random
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import omni.log
import torch


@dataclass
class ClosedLoopArguments:
    task: str
    num_envs: int = 1
    seed: int = 10
    device: str = "cuda"


class ClosedLoopPolicyInference:
    """
    This base class is used to run inference on a closed loop action policy.
    """

    def __init__(self, args: ClosedLoopArguments):
        self.args = args

    def create_sim_environment(self):
        """
        Creates a simulation environment based on the given arguments.

        Args:
            args (ClosedLoopArguments): The arguments for the simulation environment.
            device (str, optional): The device to use for the simulation. Defaults to 'cuda'.

        Returns:
            gym.Env: The created simulation environment.
        """
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

        env_name = self.args.task
        env_cfg = parse_env_cfg(env_name, device=self.args.device, num_envs=self.args.num_envs)
        env_cfg.env_name = env_name

        # Disable all recorders
        env_cfg.recorders = {}
        # extract success checking function to invoke in the main loop
        success_term = None
        if hasattr(env_cfg.terminations, "success"):
            success_term = env_cfg.terminations.success
            env_cfg.terminations.success = None
        else:
            print(
                "No success termination term was found in the environment.",
                " Will not be able to mark policy evaluation result as successful.",
            )
        # modify configuration such that the environment runs indefinitely until
        # the goal is reached or other termination conditions are met
        env_cfg.terminations.time_out = None
        
        # Enable CCD for stable simulation in inference mode
        env_cfg.sim.physx.enable_ccd = True

        # Isaac Sim writes PhysX body poses to Fabric, not USD. A camera prim
        # parented under a simulated body (eye_in_hand_cam under panda_hand)
        # then keeps its spawn-time USD parent transform -> frozen wrist view.
        import os as _os2
        if _os2.environ.get("TABERO_NO_FABRIC", "0") == "1":
            env_cfg.sim.use_fabric = False
            print("[NO_FABRIC] sim.use_fabric = False")


        # Disable object_dropped terminations that can cause unexpected episode endings
        termination_attrs = dir(env_cfg.terminations)
        for attr in termination_attrs:
            if attr.endswith('_dropped') or attr == 'object_dropped':
                print(f"Disabling termination condition: {attr}")
                setattr(env_cfg.terminations, attr, None)

        # create environment from loaded config
        env = gym.make(env_name, cfg=env_cfg).unwrapped
        # Set seed
        torch.manual_seed(self.args.seed)
        np.random.seed(self.args.seed)
        random.seed(self.args.seed)
        env.seed(self.args.seed)


        # ---- WRIST_CAM_POSE_SYNC (local fix, Isaac Sim 5.1 / IsaacLab 2.3) ----
        # eye_in_hand_cam is spawned under Robot/panda_hand but its world pose stays
        # FROZEN at spawn location (measured: |cam-hand| drifts 0.60->0.86 m while the
        # configured offset is 0.05 m). The camera therefore renders empty space and the
        # policy is effectively wrist-blind. Re-drive the pose from the hand body each
        # step. Verified: spatial std of the wrist image 2.49 -> 65.31 (agentview 66.78).
        import os as _os
        if _os.environ.get("TABERO_CAM_SYNC", "0") != "1":
            print("[WRIST_CAM_POSE_SYNC] disabled (TABERO_CAM_SYNC != 1)")
            return env, env_cfg, success_term
        try:
            import isaaclab.utils.math as _mu
            _cam = env.scene["eye_in_hand_cam"]
            _robot = env.scene["robot"]
            _hi = list(_robot.data.body_names).index("panda_hand")
            _oc = env_cfg.scene.eye_in_hand_cam.offset
            _dev = _robot.data.body_pos_w.device
            _op = torch.tensor(_oc.pos, dtype=torch.float32, device=_dev).unsqueeze(0)
            _oq = torch.tensor(_oc.rot, dtype=torch.float32, device=_dev).unsqueeze(0)

            def _wrist_cam_sync():
                hp = _robot.data.body_pos_w[:, _hi, :]
                hq = _robot.data.body_quat_w[:, _hi, :]
                n = hp.shape[0]
                pos = hp + _mu.quat_apply(hq, _op.expand(n, -1))
                quat = _mu.quat_mul(hq, _oq.expand(n, -1))
                _cam.set_world_poses(pos, quat, convention=_oc.convention)

            _orig_step = env.step
            def _step_with_cam(action):
                _wrist_cam_sync()
                return _orig_step(action)
            env.step = _step_with_cam

            _orig_reset = env.reset
            def _reset_with_cam(*a, **k):
                out = _orig_reset(*a, **k)
                _wrist_cam_sync()
                return out
            env.reset = _reset_with_cam
            print("[WRIST_CAM_POSE_SYNC] enabled (panda_hand body index %d)" % _hi)
        except Exception as _e:
            print("[WRIST_CAM_POSE_SYNC] FAILED, wrist view will stay blind:", _e)
        # ---- end WRIST_CAM_POSE_SYNC ----

        return env, env_cfg, success_term

    def run_inference(self):
        raise NotImplementedError("Subclasses must implement this method: run_inference")
