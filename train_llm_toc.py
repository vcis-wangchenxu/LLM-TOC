import argparse
import os
import torch
import numpy as np
from envs.MeltingPotWrapper import build_meltingpot_env
from algorithms.mappo import MAPPO 
from memories.RolloutBuffer import RolloutBuffer
from train_onpolicy import train as inner_train
from utils.evaluator import Evaluator
from utils.llm_oracle import LLMOracle

def compile_and_instantiate_bot(code_str):
    """ 
    Dynamically compile and instantiate the LLM-generated Bot.
    If compilation fails, catch the exception and return None to prevent training from crashing.
    """
    local_dict = {}
    try:
        # Execute the code string and load the class definition into local_dict
        exec(code_str, globals(), local_dict)
        BotClass = local_dict.get('AdversarialPolicy')
        if BotClass:
            return BotClass()
        else:
            print("[Error] Class 'AdversarialPolicy' not found in the generated code.")
            return None
    except Exception as e:
        print(f"[Error] Failed to compile or instantiate Bot code: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="LLM-TOC Bi-Level Optimization")
    
    # --- LLM-TOC Specific Arguments ---
    parser.add_argument("--env_name", type=str, default="running_with_scissors_in_the_matrix__arena", 
                        help="Melting Pot Substrate name for training")
    parser.add_argument("--outer_epochs", type=int, default=5, 
                        help="Number of LLM-TOC outer loop iterations (Curriculum expansion)")
    parser.add_argument("--inner_steps", type=int, default=100000, 
                        help="Number of environment steps per inner MARL phase")
    parser.add_argument("--llm_api_key", type=str, required=True, 
                        help="API Key for the Semantic Oracle (e.g., Aliyun Bailian DashScope API Key)")
    parser.add_argument("--llm_model", type=str, default="qwen-plus-2025-12-01", 
                        help="Model ID for the Semantic Oracle")
    
    # --- Original MARL Algorithm Inherited Arguments ---
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--run_dir", type=str, default="./results/llm_toc")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--buffer_size", type=int, default=2000, help="PPO rollout buffer size")
    parser.add_argument("--log_freq", type=int, default=10)
    parser.add_argument("--eval_freq", type=int, default=100)
    parser.add_argument("--eval_episodes", type=int, default=5)
    
    # MAPPO Network Parameters (Using default values, corresponding to your config)
    parser.add_argument("--actor_lr", type=float, default=5e-4)
    parser.add_argument("--critic_lr", type=float, default=5e-4)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--clip_param", type=float, default=0.2)
    parser.add_argument("--entropy_coef", type=float, default=0.01)
    parser.add_argument("--ppo_epoch", type=int, default=10)
    parser.add_argument("--num_mini_batch", type=int, default=1)
    parser.add_argument("--use_recurrent_policy", type=bool, default=True)
    parser.add_argument("--recurrent_N", type=int, default=1)
    
    args = parser.parse_args()

    # 1. Initialize Environments (Supports Wrapper with Bot mounting)
    print("\n[Init] Building Melting Pot Environments...")
    env = build_meltingpot_env(args.env_name, frame_stack=4)
    eval_env = build_meltingpot_env(args.env_name, frame_stack=4)
    env_info = env.get_env_info()

    # 2. Initialize MAPPO Agent and Buffer
    print("[Init] Initializing MAPPO Agent and Buffer...")
    agent = MAPPO(args, env_info)
    buffer = RolloutBuffer(args, env_info)
    evaluator = Evaluator(eval_env, agent, args.device, policy_type='on-policy', seed=args.seed)
    
    # 3. Initialize LLM Oracle
    print("[Init] Initializing Semantic Oracle (LLM)...")
    oracle = LLMOracle(api_key=args.llm_api_key, model=args.llm_model)
    
    # Used to store generated adversarial policy instances
    bot_population = []

    # ==========================================
    # LLM-TOC Bi-Level Optimization Loop
    # ==========================================
    for k in range(args.outer_epochs):
        print(f"\n{'='*50}")
        print(f" LLM-TOC Outer Epoch {k+1}/{args.outer_epochs} ")
        print(f" Current Adversarial Population Size: {len(bot_population)}")
        print(f"{'='*50}")
        
        # ---------------------------------------------------------
        # Phase 1: Inner Loop (Student MARL Training)
        # ---------------------------------------------------------
        print("\n[Phase 1] Inner Loop: Training Student Agent via MARL...")
        args.max_steps = args.inner_steps # Set training steps for this round
        
        # Mount the current bot_population to the training environment
        env.add_bots(bot_population) 
        
        # Call the original on-policy training logic
        inner_train(args, env, eval_env, agent, buffer)
        
        # ---------------------------------------------------------
        # Phase 2: Gradient Saliency Diagnosis & Evaluation
        # ---------------------------------------------------------
        print("\n[Phase 2] Evaluation & Extracting Gradient Saliency Diagnosis...")
        eval_env.add_bots(bot_population) # Mount the same Bots during evaluation
        
        # threshold sets the TD-Error threshold for triggering saliency extraction
        diagnosis = evaluator.evaluate_and_diagnose(threshold=0.5, gamma=args.gamma)
        print(f"\n---> Diagnosis Report:\n{diagnosis}")
        
        # If this is the last outer epoch, no need to generate new Bots
        if k == args.outer_epochs - 1:
            break
            
        # ---------------------------------------------------------
        # Phase 3: Outer Loop (Generating Adversarial Policy via Semantic Oracle)
        # ---------------------------------------------------------
        print("\n[Phase 3] Outer Loop: Generating Adversarial Policy via Semantic Oracle...")
        bot_code = oracle.generate_adversarial_policy(diagnosis, env_info['n_actions'])
        
        print("\n---> Generated Python Code:")
        print(bot_code)
        
        # Dynamically compile and inject new Bot into Population
        new_bot = compile_and_instantiate_bot(bot_code)
        if new_bot is not None:
            bot_population.append(new_bot)
            print(f"\n[Success] Injected new Bot into the curriculum.")
        else:
            print("\n[Warning] Bot injection failed. Retrying in the next epoch...")

    print("\n" + "="*50)
    print(" LLM-TOC Training Completed Successfully!")
    print("="*50)
    
    # Cleanup
    env.close()
    eval_env.close()

if __name__ == "__main__":
    main()