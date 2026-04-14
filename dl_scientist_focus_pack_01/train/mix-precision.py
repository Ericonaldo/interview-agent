import torch
import torch.nn as nn
import torch.optim as optim

device = "cuda"
amp_dtype = torch.bfloat16   # 改成 torch.float16 就切到 FP16
use_scaler = (amp_dtype == torch.float16)

model = MyModel().to(device)
optimizer = optim.AdamW(model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

model.train()
for step, (x, y) in enumerate(train_loader):
    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)

    optimizer.zero_grad(set_to_none=True)

    with torch.amp.autocast("cuda", dtype=amp_dtype):
        logits = model(x)
        loss = criterion(logits, y)

    if use_scaler:
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()