# Contributing

- Run `pytest` before sending a change. The CPU tests need no GPU; please run the GPU tests too if you have one.
- Keep it general: no code that checks a model's name or type. A new attention feature belongs in the tracer/planner/codegen
  so that every model using it benefits.
- Never loosen a verification threshold to make a model pass. Report the failure instead.
- Benchmarks: report the GPU, versions, every run (not only the best) and any case where the baseline wins.
- New benchmark results on other GPUs (especially data-centre GPUs) are very welcome.
