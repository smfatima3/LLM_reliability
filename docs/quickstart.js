"use strict";
(() => {
  const menu = document.getElementById("framework");
  const fields = ["pip", "snippet", "setup-help"].map(id => document.getElementById(id));
  const trainer = fields.map(node => node.textContent);
  const torch = [
    "python -m pip install https://github.com/smfatima3/LLM_reliability/releases/download/v0.1.0/rmetric_llm-0.1.0-py3-none-any.whl",
    `from rmetric import TrainingMonitor

monitor = TrainingMonitor()
# Inside your loop, after validation
sample = monitor.observe(
    step, validation_loss
)
if sample["new_alert"]:
    print("Warning at step", step)`,
    "For an existing PyTorch environment. Create the monitor once and use an increasing optimizer step and a scalar validation loss."
  ];
  const buttons = document.querySelectorAll("[data-copy]");
  function render() {
    const content = menu.value === "torch" ? torch : trainer;
    fields.forEach((field, index) => { field.textContent = content[index]; });
    buttons.forEach(button => { button.textContent = "Copy"; });
  }
  menu.addEventListener("change", render);
  render();
  for (const button of buttons) {
    button.addEventListener("click", async () => {
      const node = document.getElementById(button.dataset.copy);
      try {
        await navigator.clipboard.writeText(node.textContent);
        button.textContent = "Copied";
      } catch {
        const range = document.createRange();
        range.selectNodeContents(node);
        window.getSelection().removeAllRanges();
        window.getSelection().addRange(range);
        button.textContent = "Selected";
      }
      setTimeout(() => { button.textContent = "Copy"; }, 2000);
    });
  }
})();
