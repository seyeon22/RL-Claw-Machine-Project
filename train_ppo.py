from __future__ import annotations

from claw_env import GAMMA
from train_sac import device_for, run_training, train_args


def main():
    ap = train_args("PPO / Recurrent PPO 로 집게 힘·속도 학습")
    ap.add_argument("--recurrent", action="store_true", help="Recurrent PPO (sb3_contrib, LSTM 128)")
    args = ap.parse_args()
    pk = dict(seed=args.seed, learning_rate=3e-4, gamma=GAMMA, gae_lambda=0.95, n_steps=512, clip_range=0.2, ent_coef=0.0,
              batch_size=256, n_epochs=10)

    def build(env):
        if args.recurrent:
            from sb3_contrib import RecurrentPPO
            return RecurrentPPO("MlpLstmPolicy", env, device=device_for(args, default_gpu=True),
                                policy_kwargs=dict(net_arch=[256, 256], lstm_hidden_size=128, log_std_init=-1.0), **pk)
        from stable_baselines3 import PPO
        return PPO("MlpPolicy", env, device=device_for(args, default_gpu=False),
                   policy_kwargs=dict(net_arch=[256, 256], log_std_init=-1.0), **pk)
    run_training("rppo" if args.recurrent else "ppo", args, build, norm_reward=True)


if __name__ == "__main__":
    main()
