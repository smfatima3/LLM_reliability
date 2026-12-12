"""An offline PyTorch loop with two CPU workers and manual gradient averaging."""
import copy

import torch
from rmetric import TrainingMonitor
from rmetric.pytorch import gradient_norm


def main():
    torch.manual_seed(42)
    model = torch.nn.Linear(3, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    workers = [copy.deepcopy(model) for _ in range(2)]
    x = torch.randn(48, 3)
    y = x.sum(dim=1, keepdim=True)
    loss_fn = torch.nn.MSELoss()
    monitor = TrainingMonitor()

    for step in range(1, 51):
        optimizer.zero_grad(set_to_none=True)
        for i, worker in enumerate(workers):
            batch = slice(i * 16, (i + 1) * 16)
            worker.load_state_dict(model.state_dict())
            worker.zero_grad(set_to_none=True)
            target = y[batch]
            # Disturb one worker's targets for a few steps to illustrate an alert.
            if i == 1 and 35 <= step <= 42:
                target = target + (step - 34)
            loss_fn(worker(x[batch]), target).backward()

        norms = [gradient_norm(worker) for worker in workers]
        for param, *replicas in zip(model.parameters(), *(w.parameters() for w in workers)):
            param.grad = torch.stack([p.grad for p in replicas]).mean(dim=0)
        optimizer.step()
        with torch.no_grad():
            val_loss = loss_fn(model(x[32:]), y[32:]).item()
        sample = monitor.observe(step, val_loss, worker_norms=norms)
        if sample["new_alert"]:
            print("Inspect worker logs at step", step, "with score", sample["r_metric"])
    print("Completed all 50 steps.")


if __name__ == "__main__":
    main()
