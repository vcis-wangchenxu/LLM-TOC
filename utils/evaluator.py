import numpy as np
import torch
from utils.util import set_seed

class Evaluator:
    """
    Evaluator class for Melting Pot (compatible with MeltingPotAsyncVectorEnv).
    Handles dictionary observations and batched actions.
    Includes LLM-TOC Gradient Saliency Diagnosis.
    """
    def __init__(self, env, agent, device, policy_type='off-policy', seed=None):
        self.env = env
        self.agent = agent
        self.device = device
        self.policy_type = policy_type 
        self.seed = seed

        self.env_info = self.env.get_env_info()
        self.n_agents = self.env_info['n_agents']
        self.obs_vector_dim = self.env_info['obs_vector_dim']
        
        print(f"[Evaluator] Initialized | Policy: {self.policy_type} | Seed: {self.seed}")

    def _is_on_policy(self) -> bool:
        policy = (self.policy_type or "").lower().strip()
        if policy.startswith("on"):
            return True
        if "on-policy" in policy:
            return True
        return False

    def _set_agent_mode(self, training: bool) -> None:
        """Best-effort mode switching for agents that may not implement .train()/.eval()."""
        if hasattr(self.agent, "train") and callable(getattr(self.agent, "train")) and \
           hasattr(self.agent, "eval") and callable(getattr(self.agent, "eval")):
            if training:
                self.agent.train()
            else:
                self.agent.eval()
            return

        def _set(obj):
            if obj is None:
                return
            if hasattr(obj, "train") and callable(getattr(obj, "train")):
                obj.train(training)

        for attr in ("actor", "critic", "actors", "critics", "agent", "agents", "target_agent", "target_agents"):
            _set(getattr(self.agent, attr, None))

    def evaluate(self, n_episodes=5, seed=None):
        """ Original standard evaluation method (no gradient calculation) """
        self._set_agent_mode(training=False)
        rewards = []

        set_seed(seed if seed is not None else self.seed)
        
        for _ in range(n_episodes):
            obs, infos = self.env.reset()

            B, N, C, H, W = obs['rgb'].shape
            state_flatten = obs['rgb'].reshape(B, -1, H, W)

            state_global = None
            if infos and isinstance(infos, list) and 'global_state' in infos[0]:
                s_global = np.stack([info['global_state']['world_rgb'] for info in infos], axis=0)
                state_global = np.transpose(s_global.astype(np.float32) / 255.0, (0, 3, 1, 2))

            hidden = self.agent.init_hidden(1)
            episode_reward = 0
            done = False
            
            while not done:
                with torch.no_grad():
                    rgb = torch.from_numpy(obs['rgb']).to(self.device)
                    vector = None
                    if self.obs_vector_dim > 0 :
                        vector = torch.from_numpy(obs['vector']).to(self.device)
                    
                    obs_input = {'rgb': rgb, 'vector': vector}

                    if self._is_on_policy():
                        state_tensor = torch.from_numpy(state_flatten).to(self.device)
                        global_state_tensor = None
                        if state_global is not None:
                            global_state_tensor = torch.from_numpy(state_global).to(self.device)

                        _, actions, _, next_hidden = self.agent.take_action(
                            obs=obs_input,
                            state=state_tensor,
                            global_state=global_state_tensor,
                            hidden_state=hidden,
                        )
                    else:
                        actions, next_hidden = self.agent.take_action(
                            obs_input, hidden, current_step=0, evaluation=True
                        )
                
                if isinstance(actions, torch.Tensor):
                    actions = actions.cpu().numpy()
                
                step_ret = self.env.step(actions)
                
                if len(step_ret) == 4:
                    next_obs, reward, dones, infos = step_ret
                else:
                    next_obs, reward, dones, truncated, infos = step_ret
                
                episode_reward += np.sum(reward)
                obs = next_obs
                hidden = next_hidden

                if self._is_on_policy():
                    B, N, C, H, W = obs['rgb'].shape
                    state_flatten = obs['rgb'].reshape(B, -1, H, W)

                    state_global = None
                    if infos and isinstance(infos, list) and 'global_state' in infos[0]:
                        s_global = np.stack([info['global_state']['world_rgb'] for info in infos], axis=0)
                        state_global = np.transpose(s_global.astype(np.float32) / 255.0, (0, 3, 1, 2))
                
                if np.any(dones):
                    done = True
            
            rewards.append(episode_reward)

        self._set_agent_mode(training=True)
        return np.mean(rewards)

    # =========================================================================
    # LLM-TOC Core Addition: Gradient Saliency Feedback Diagnosis
    # =========================================================================
    def evaluate_and_diagnose(self, threshold=0.5, gamma=0.99, seed=None):
        """
        Run one evaluation episode with gradient tracking enabled.
        If a Value Surprise (actual return deviates from expectation) occurs, compute the gradient of the input feature map,
        extract the saliency map, and return a natural language diagnosis.
        """
        # Note: Must set to train mode here to ensure gradients can be computed (some networks freeze in eval mode)
        self._set_agent_mode(training=True) 
        
        set_seed(seed if seed is not None else self.seed)
        obs, infos = self.env.reset()
        
        # Initialize hidden state
        hidden = self.agent.init_hidden(1)
        done = False
        
        critical_moments = []
        last_value = None
        step_count = 0
        
        while not done:
            # 1. Construct input tensor with requires_grad=True
            rgb_tensor = torch.from_numpy(obs['rgb']).to(self.device).requires_grad_(True)
            vector_tensor = None
            if self.obs_vector_dim > 0:
                vector_tensor = torch.from_numpy(obs['vector']).to(self.device)
            
            obs_input = {'rgb': rgb_tensor, 'vector': vector_tensor}

            # 2. Forward pass (without torch.no_grad)
            if self._is_on_policy():
                B, N, C, H, W = obs['rgb'].shape
                state_flatten = obs['rgb'].reshape(B, -1, H, W)
                state_tensor = torch.from_numpy(state_flatten).to(self.device)
                
                state_global = None
                if infos and isinstance(infos, list) and 'global_state' in infos[0]:
                    s_global = np.stack([info['global_state']['world_rgb'] for info in infos], axis=0)
                    state_global = np.transpose(s_global.astype(np.float32) / 255.0, (0, 3, 1, 2))
                global_state_tensor = torch.from_numpy(state_global).to(self.device) if state_global is not None else None

                values, actions, _, next_hidden = self.agent.take_action(
                    obs=obs_input,
                    state=state_tensor,
                    global_state=global_state_tensor,
                    hidden_state=hidden,
                )
            else:
                actions, next_hidden = self.agent.take_action(
                    obs_input, hidden, current_step=step_count, evaluation=True
                )
                # Off-policy: if direct value output is not supported, set to 0 (for demonstration only)
                # In practice, you can call the Q-network's forward method to get current_v
                values = torch.zeros((1, N, 1)).to(self.device)
            
            # Here, simply take the mean Value of the agent group
            current_v = values.mean()

            # 3. Interact with the environment
            act_np = actions.detach().cpu().numpy() if isinstance(actions, torch.Tensor) else actions
            step_ret = self.env.step(act_np)
            
            if len(step_ret) == 4:
                next_obs, rewards, dones, infos = step_ret
            else:
                next_obs, rewards, dones, truncated, infos = step_ret
                
            reward_mean = np.mean(rewards)
            
            # 4. Compute Value Surprise and trigger Saliency Map
            if last_value is not None:
                # TD-Error as a measure of Value Surprise
                delta_t = abs(reward_mean + gamma * current_v.item() - last_value)
                
                # If deviation exceeds threshold, a 'surprising' good or bad event occurred (critical frame)
                if delta_t > threshold:
                    # Backpropagate to get the gradient w.r.t. RGB observation (since we didn't compute loss, directly derive from value)
                    current_v.backward(retain_graph=True)
                    
                    # Saliency map: take the max absolute gradient value along the channel dimension -> shape: (Batch, N, H, W)
                    saliency_map = rgb_tensor.grad.abs().max(dim=2)[0] 
                    
                    # Extract the saliency map (11x11) for the focal agent (Agent 0)
                    saliency_np = saliency_map.detach().cpu().numpy()[0, 0] 
                    
                    # Divide the 11x11 grid into attention regions
                    h, w = saliency_np.shape
                    quadrants = {
                        "Top-Left": np.mean(saliency_np[:h//2, :w//2]),
                        "Top-Right": np.mean(saliency_np[:h//2, w//2:]),
                        "Bottom-Left": np.mean(saliency_np[h//2:, :w//2]),
                        "Bottom-Right": np.mean(saliency_np[h//2:, w//2:]),
                        "Center": np.mean(saliency_np[h//4:3*h//4, w//4:3*w//4])
                    }
                    # Find the area with the highest attention
                    highest_attn_area = max(quadrants, key=quadrants.get)
                    
                    diag_text = (f"Critical Frame at Step {step_count}. Value Surprise = {delta_t:.2f}. "
                                 f"The student agent's visual attention was overly focused on the '{highest_attn_area}' area. "
                                 f"This interaction resulted in an immediate average reward of {reward_mean:.2f}.")
                    critical_moments.append(diag_text)
            
            # Clean up gradients of the network model and input tensor for the next step
            self.agent.zero_grad()
            if rgb_tensor.grad is not None:
                rgb_tensor.grad.zero_()
            
            # State update
            last_value = current_v.item()
            obs = next_obs
            hidden = next_hidden.detach() # Block BPTT to avoid memory explosion
            step_count += 1
            
            if np.any(dones):
                done = True
                
        # Summarize and generate the final diagnosis report (for LLM)
        if critical_moments:
            # Take the last 3 most critical mistakes to avoid overly long prompts
            final_diagnosis = "\n".join(critical_moments[-3:]) 
        else:
            final_diagnosis = "The agent performed reasonably stably without major critical value drops. However, look for subtle strategic exploits."
            
        # Restore training mode
        self._set_agent_mode(training=True)
        return final_diagnosis