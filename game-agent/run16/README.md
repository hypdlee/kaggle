# run16: 0.360 stack + analyst that writes a real-time controller (cell 12g)

Why: on a sample game a perfect player scores 0.825 reacting at once and 0.259 with a 0.4 s delay (kozykappa's
measurement); our actor replies in 0.25-0.4 s per input. Every public notebook shares that ceiling (0.33-0.36).
The model now works in the background (reasoning on, one conversation per game, Python tests on recent frames) and
writes policy(s), which runs on the CPU at every 0.2 s tick. The 0.360 actor plays menus and whatever the controller
hands over. Mock-tested: test runs return output to the model, the controller installs and plays 148 of 150 ticks.
Smoke eval (eval15, 4 games x 3 min) checks it with the real model before submitting.

## Smoke eval (eval15, 4 jam games x 3 min, real model)
Works: the controller played 492/812 ticks (lazer_car, norm 1.0), 610/808 (falling_down, 0.0), 424/854 (hyperspace, 0.0),
roads 1.0. Analyst rounds are slow: 6-8 per 3-minute game, and in most of them the reasoning used the whole
2,400-token budget, so the no-thinking fallback answered. Mean 0.500 on these 4 games (not comparable to anything;
offline scores do not predict the LB).
Notebook log (version 4): clean, "analyst + controller on | thinking on", agent loaded, placeholder written; the model
server was slow this time (serving at 782 s with the model still starting; it keeps loading while the first game runs).

## Result

Public 0.301, below the old design's 0.317-0.339. run17 (reasoning off) still scoring.
