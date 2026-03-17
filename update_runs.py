import json
import glob

for nb_file in glob.glob("*.ipynb"):
    with open(nb_file, "r", encoding="utf-8") as f:
        nb = json.load(f)
    print(f"Checking {nb_file}")
    changed = False
    for cell in nb["cells"]:
        if cell["cell_type"] == "code" and "CONFIG = dict(" in "".join(cell["source"]):
            source = "".join(cell["source"])
            if "num_runs" not in source:
                cell["source"] = [line + ("    num_runs         = 4,\n" if "seed" in line else "") for line in cell["source"]]
                changed = True
        elif cell["cell_type"] == "code" and "for epoch in range(1, CONFIG[\"epochs\"] + 1):" in "".join(cell["source"]):
            
            old_loop = cell["source"]
            new_loop = [
                "test_maes = []\n",
                "val_maes = []\n",
                "for run in range(1, CONFIG.get(\"num_runs\", 1) + 1):\n",
                "    print(f\"\\n{'='*20} RUN {run} {'='*20}\")\n",
                "    seed_everything(CONFIG['seed'] + run - 1)\n",
                "    \n",
                "    # Re-initialize model, optimizer, scheduler for each run\n",
                "    model = DeltaGPSModel(CONFIG).to(device) if 'DeltaGPSModel' in globals() else GraphGPSModel(CONFIG).to(device)\n",
                "    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])\n",
                "    scheduler = get_cosine_schedule(optimizer, CONFIG['lr_warmup_epochs'], CONFIG['epochs'], CONFIG.get('lr_min', 1e-6), len(train_loader))\n",
                "    \n",
                "    best_val_mae = float(\"inf\")\n",
                "    ckpt_path = f\"run_{run}_best_model.pt\"\n",
                "    \n"
            ]
            
            # Extract the actual training loop
            loop_idx = next(i for i, line in enumerate(old_loop) if "for epoch in range" in line)
            for line in old_loop[loop_idx:]:
                # indent it properly
                if line.endswith(";\n") or line.endswith("\n"):
                    new_loop.append("    " + line)
                else:
                    new_loop.append("    " + line + "\n")
            
            new_loop += [
                "    \n",
                "    model.load_state_dict(torch.load(ckpt_path, map_location=device))\n",
                "    test_mae = evaluate(model, test_loader, device)\n",
                "    if isinstance(test_mae, tuple): test_mae = test_mae[0] # Handle models returning multiple things like DeltaGPS\n",
                "    print(f\"\\nRun {run} Test MAE: {test_mae:.5f}\\n\")\n",
                "    test_maes.append(test_mae)\n",
                "    val_maes.append(best_val_mae)\n",
                "\n",
                "mean_test_mae = np.mean(test_maes)\n",
                "std_test_mae = np.std(test_maes)\n",
                "print(\"=\" * 50)\n",
                "print(f\"FINAL RESULTS ({CONFIG.get('num_runs', 1)} RUNS):\")\n",
                "print(f\"Test MAE:  {mean_test_mae:.5f} ± {std_test_mae:.5f}\")\n",
                "print(f\"Val MAE:   {np.mean(val_maes):.5f} ± {np.std(val_maes):.5f}\")\n",
                "print(\"=\" * 50)\n"
            ]
            cell["source"] = new_loop
            changed = True
            
    if changed:
        with open(nb_file, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1)
        print(f"Updated {nb_file}")
