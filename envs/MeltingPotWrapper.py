import logging
import os
from collections import deque
import numpy as np
from typing import Dict, List, Any, Tuple, Union
import pygame

from meltingpot import substrate
from meltingpot import scenario
from meltingpot.configs import substrates as substrate_configs
from meltingpot.configs import scenarios as scenario_configs

# os.environ['SDL_AUDIODRIVER'] = 'dummy'
logging.getLogger('absl').setLevel(logging.ERROR)

VECTOR_OBS_EXCLUDE_KEYS = frozenset(['RGB', 'WORLD.RGB', 'COLLECTIVE_REWARD'])    

class FeatureMapProcessor:
    """ 
    LLM-TOC Core Component: 
    Discretize original 88x88 RGB images into 11x11 semantic feature maps and perform Frame Stacking.
    Aligning the observation space input to the Student with the reasoning granularity of the LLM.
    """
    def __init__(self, stack_size=4, grid_size=11, block_size=8, max_channels=15):
        self.stack_size = stack_size
        self.grid_size = grid_size
        self.block_size = block_size
        self.max_channels = max_channels
        self.color_map = {}
        self.frames_dict = {} 

    def reset(self, n_agents):
        """Reset history frame queues for all agents"""
        self.frames_dict = {i: deque(maxlen=self.stack_size) for i in range(n_agents)}

    def process(self, obs_list: List[Dict[str, Any]]) -> np.ndarray:
        if not obs_list:
            return np.array([], dtype=np.float32)
        
        # Ensure dictionary size matches
        if len(self.frames_dict) != len(obs_list):
            self.reset(len(obs_list))

        current_frames = []
        for i, obs in enumerate(obs_list):
            if 'RGB' in obs:
                rgb = obs['RGB'] # (88, 88, 3)
                
                # 1. Discretization: Take the center pixel of each 8x8 block to represent that block
                downsampled = rgb[self.block_size//2 :: self.block_size, 
                                  self.block_size//2 :: self.block_size, :] # (11, 11, 3)
                
                # 2. Convert to feature map (Feature Map)
                feature_map = np.zeros((self.max_channels, self.grid_size, self.grid_size), dtype=np.float32)
                for y in range(self.grid_size):
                    for x in range(self.grid_size):
                        color_tuple = tuple(downsampled[y, x])
                        if color_tuple not in self.color_map:
                            if len(self.color_map) < self.max_channels:
                                self.color_map[color_tuple] = len(self.color_map)
                            else:
                                self.color_map[color_tuple] = 0 # Fallback mechanism
                        c_idx = self.color_map[color_tuple]
                        feature_map[c_idx, y, x] = 1.0
                
                # 3. Frame queue update
                self.frames_dict[i].append(feature_map)
                
                # Pad history frames immediately after reset
                while len(self.frames_dict[i]) < self.stack_size:
                    self.frames_dict[i].append(feature_map)
                
                # 4. Frame Stacking: (C*k, H, W)
                stacked = np.concatenate(self.frames_dict[i], axis=0)
                current_frames.append(stacked)
                
        if not current_frames:
            return np.array([], dtype=np.float32)
        return np.stack(current_frames, axis=0) # (N_Agents, C*k, H, W)

def _extract_vector_and_stack(obs_list: List[Dict[str, Any]], 
                        vector_keys: List[str]) -> np.ndarray:
    batch_vectors = []
    for obs in obs_list:    
        flat_parts = []
        for key in vector_keys:
            if key in obs:
                flat_parts.append(np.asarray(obs[key]).flatten())
        if flat_parts:
            agent_vec = np.concatenate(flat_parts, dtype=np.float32)
            batch_vectors.append(agent_vec)
        else:
            batch_vectors.append(np.array([], dtype=np.float32))
    return np.stack(batch_vectors, axis=0) 

class _SubstrateWrapper:
    """ Wrapper for Melting Pot Substrate (For training, supports LLM Bot mounting) """
    def __init__(self, substrate_name: str, frame_stack=4):
        self.substrate_name = substrate_name
        self._config = substrate.get_config(self.substrate_name)
        self._roles = self._config.default_player_roles
        self.n_total_agents = len(self._roles)
        
        # --- LLM-TOC Core Variables ---
        self.bots = [] 
        self.n_student_agents = self.n_total_agents 
        
        self._action_set = self._config.action_set
        self.n_actions = self._config.action_spec.num_values
        self._env = substrate.build_from_config(self._config, roles=self._roles)

        lab2d_settings = self._config.lab2d_settings_builder(roles=self._roles, config=self._config)
        self.episode_limit = lab2d_settings.get("maxEpisodeLengthFrames", 1000)
        self._step_count = 0

        agent_spec = self._config.timestep_spec.observation
        self.vector_keys = []
        self.obs_vector_dim = 0
        for key, spec in agent_spec.items():
            if key in VECTOR_OBS_EXCLUDE_KEYS:
                continue
            self.obs_vector_dim += int(np.prod(spec.shape))
            self.vector_keys.append(key)
        self.vector_keys.sort()
        
        # Feature map processing initialization
        self.feature_processor = FeatureMapProcessor(stack_size=frame_stack)
        self.obs_rgb_shape = (self.feature_processor.max_channels * frame_stack, 11, 11)

        self.global_shape = None
        if "WORLD.RGB" in agent_spec:
            self.global_shape = agent_spec["WORLD.RGB"].shape

    def add_bots(self, bot_instances: List[Any]):
        """ Dynamically mount LLM-generated adversarial bots """
        self.bots = bot_instances
        self.n_student_agents = self.n_total_agents - len(self.bots)
        if self.n_student_agents < 1:
            raise ValueError("Must leave at least 1 agent as the Student!")

    def get_env_info(self) -> dict:
        state_shape = None
        if self.obs_rgb_shape:
            C, H, W = self.obs_rgb_shape
            state_shape = (self.n_student_agents * C, H, W)

        return {
            "n_agents": self.n_student_agents, # Only expose Student to MARL algorithm
            "n_actions": self.n_actions,
            "obs_rgb_shape": self.obs_rgb_shape,     
            "obs_vector_dim": self.obs_vector_dim,   
            "global_shape": self.global_shape,       
            "state_shape": state_shape               
        }

    def _format_obs(self, timestep) -> Dict[str, np.ndarray]:
        # Only extract Student observation
        obs_list = timestep.observation[:self.n_student_agents]
        return {
            "rgb": self.feature_processor.process(obs_list),
            "vector": _extract_vector_and_stack(obs_list, self.vector_keys)
        }

    def reset(self) -> Tuple[Dict[str, np.ndarray], Dict]:
        self._step_count = 0
        self.feature_processor.reset(self.n_student_agents)
        self._last_timestep = self._env.reset()
        
        obs = self._format_obs(self._last_timestep)
        info = {} 

        if self._last_timestep.observation:
            raw_obs_0 = self._last_timestep.observation[0]
            if self.global_shape and 'WORLD.RGB' in raw_obs_0:
                info['global_state'] = {'world_rgb': raw_obs_0['WORLD.RGB']}
            if 'COLLECTIVE_REWARD' in raw_obs_0:
                info['collective_reward'] = raw_obs_0['COLLECTIVE_REWARD']
        
        return obs, info

    def step(self, student_actions: Union[List[int], np.ndarray]) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, Dict]:
        if isinstance(student_actions, np.ndarray):
            student_actions = student_actions.tolist()
            
        full_actions = list(student_actions)
        
        # --- Let the mounted Bot make decisions ---
        if self.bots:
            bot_obs_list = self._last_timestep.observation[self.n_student_agents:]
            for i, bot in enumerate(self.bots):
                # Bot receives raw dictionary observation, convenient for writing if/else logic
                bot_act = bot.step(bot_obs_list[i])
                full_actions.append(bot_act)
            
        self._last_timestep = self._env.step(full_actions)
        self._step_count += 1

        obs = self._format_obs(self._last_timestep)
        
        # Rewards and done only capture Student part
        rewards = np.array(self._last_timestep.reward[:self.n_student_agents], dtype=np.float32)
        done = self._last_timestep.last() or (self._step_count >= self.episode_limit)
        dones = np.full(self.n_student_agents, done, dtype=bool)

        info = {}
        raw_obs_0 = self._last_timestep.observation[0]
        if self.global_shape and 'WORLD.RGB' in raw_obs_0:
            info['global_state'] = {'world_rgb': raw_obs_0['WORLD.RGB']}
        if 'COLLECTIVE_REWARD' in raw_obs_0:
            info['collective_reward'] = raw_obs_0['COLLECTIVE_REWARD']

        return obs, rewards, dones, info

    def render(self) -> np.ndarray:
        if self._last_timestep is None:
            raise RuntimeError("Call reset() first")
        return self._last_timestep.observation[0].get('WORLD.RGB', np.zeros(self.global_shape, dtype=np.uint8))

    def close(self):
        self._env.close()

class _ScenarioWrapper:
    """ Wrapper for Melting Pot Scenario (For Zero-Shot testing) """
    def __init__(self, scenario_name: str, frame_stack=4):
        self.scenario_name = scenario_name
        self._config = scenario.get_config(scenario_name)
        self._env = scenario.build(scenario_name)
        
        self._is_focal = self._config.is_focal
        self.n_agents = sum(self._is_focal)
        
        self._action_spec = self._env.action_spec()[0]
        self.n_actions = self._action_spec.num_values
        
        agent_spec = self._env.observation_spec()[0]
        self.vector_keys = []
        self.obs_vector_dim = 0
        for key, spec in agent_spec.items():
            if key in VECTOR_OBS_EXCLUDE_KEYS:
                continue
            self.obs_vector_dim += int(np.prod(spec.shape))
            self.vector_keys.append(key)
        self.vector_keys.sort()

        self.feature_processor = FeatureMapProcessor(stack_size=frame_stack)
        self.obs_rgb_shape = (self.feature_processor.max_channels * frame_stack, 11, 11)

        self._substrate_config = substrate.get_config(self._config.substrate)
        self.global_shape = None
        if "WORLD.RGB" in self._substrate_config.timestep_spec.observation:
            self.global_shape = self._substrate_config.timestep_spec.observation["WORLD.RGB"].shape

    def get_env_info(self) -> dict:
        state_shape = None
        if self.obs_rgb_shape:
            C, H, W = self.obs_rgb_shape
            state_shape = (self.n_agents * C, H, W)
            
        return {
            "n_agents": self.n_agents,
            "n_actions": self.n_actions,
            "obs_rgb_shape": self.obs_rgb_shape,
            "obs_vector_dim": self.obs_vector_dim,
            "global_shape": self.global_shape,
            "state_shape": state_shape
        }

    def _format_obs(self, timestep) -> Dict[str, np.ndarray]:
        obs_list = timestep.observation
        return {
            "rgb": self.feature_processor.process(obs_list),
            "vector": _extract_vector_and_stack(obs_list, self.vector_keys)
        }

    def _get_world_rgb(self) -> np.ndarray:
        try:
            return self._env._substrate.observation()[0]['WORLD.RGB']
        except:
            return np.zeros(self.global_shape, dtype=np.uint8) if self.global_shape else None

    def reset(self) -> Tuple[Dict[str, np.ndarray], Dict]:
        self._step_count = 0
        self.feature_processor.reset(self.n_agents)
        self._last_timestep = self._env.reset()

        obs = self._format_obs(self._last_timestep)
        info = {}
        if self._last_timestep.observation:
            raw_obs_0 = self._last_timestep.observation[0]
            if self.global_shape and 'WORLD.RGB' in raw_obs_0:
                info['global_state'] = {'world_rgb': raw_obs_0['WORLD.RGB']}
            if 'COLLECTIVE_REWARD' in raw_obs_0:
                info['collective_reward'] = raw_obs_0['COLLECTIVE_REWARD']

        return obs, info

    def step(self, actions: Union[List[int], np.ndarray]) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, Dict]:
        if isinstance(actions, np.ndarray):
            actions = actions.tolist()
            
        self._last_timestep = self._env.step(actions)
        self._step_count += 1
        
        obs = self._format_obs(self._last_timestep)
        rewards = np.array(self._last_timestep.reward, dtype=np.float32)
        
        lab2d_settings = self._substrate_config.lab2d_settings_builder(
            roles=self._substrate_config.default_player_roles, 
            config=self._substrate_config
        )
        limit = lab2d_settings.get("maxEpisodeLengthFrames", 1000)
        
        done = self._last_timestep.last() or (self._step_count >= limit)
        dones = np.full(self.n_agents, done, dtype=bool)

        info = {}
        if self.global_shape:
            info['global_state'] = {'world_rgb': self._get_world_rgb()}
            
        if self._last_timestep.observation and 'COLLECTIVE_REWARD' in self._last_timestep.observation[0]:
            info['collective_reward'] = self._last_timestep.observation[0]['COLLECTIVE_REWARD']

        return obs, rewards, dones, info

    def render(self) -> np.ndarray:
        return self._get_world_rgb()

    def close(self):
        self._env.close()

def build_meltingpot_env(env_name: str, frame_stack: int = 4):
    """
    Constructs a Melting Pot environment (either Substrate or Scenario).
    """
    if env_name in substrate_configs.SUBSTRATES:
        return _SubstrateWrapper(substrate_name=env_name, frame_stack=frame_stack)
    elif env_name in scenario_configs.SCENARIO_CONFIGS:
        return _ScenarioWrapper(scenario_name=env_name, frame_stack=frame_stack)
    else:
        raise ValueError(
            f"Unknown Melting Pot environment name: '{env_name}'.\n"
        )

# [Pygame test logic remains mostly the same, omitted here for brevity if you don't need it changed, 
# but the environment now outputs properly stacked features.]