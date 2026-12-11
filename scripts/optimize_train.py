from pathlib import Path

train_path = Path("MadCLIP/train.py")
code = train_path.read_text(encoding="utf-8")

# 1. Desactivar prompt interactivo de WandB permanentemente
if 'WANDB_MODE' not in code:
    code = 'import os\nos.environ["WANDB_MODE"] = "disabled"\n' + code

# 2. Agregar argumento --eval_freq (evaluar cada 20 épocas y en la última época)
target_arg = 'parser.add_argument(\'--visionA\', type=str, default="MFCFC", help="Type of adapter layers")'
new_arg = target_arg + '\n    parser.add_argument(\'--eval_freq\', type=int, default=20, help="Evaluate test set every N epochs")'
if '--eval_freq' not in code:
    code = code.replace(target_arg, new_arg)

# 3. Evaluar solo cada eval_freq épocas o en la última época (args.epoch - 1)
code = code.replace(
    'if epoch > -1:',
    'if ((epoch + 1) % args.eval_freq == 0) or (epoch == args.epoch - 1):'
)

# 4. Guardar cada experimento con su --exp_name para no sobrescribir checkpoints
code = code.replace(
    "ckp_path = os.path.join(args.save_path, f'{args.obj}.pth')",
    "fname = f'{args.exp_name}.pth' if args.exp_name else f'{args.obj}.pth'\n                    ckp_path = os.path.join(args.save_path, fname)"
)

train_path.write_text(code, encoding="utf-8")
print("[OK] MadCLIP/train.py optimizado (WandB offline, --eval_freq=20, checkpoints por experimento).")