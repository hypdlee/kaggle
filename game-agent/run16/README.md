# run16: 0.360 stack + analyst that writes a real-time controller (cell 12g)

Why: on a sample game a perfect player scores 0.825 reacting at once and 0.259 with a 0.4 s delay (kozykappa's
measurement); our actor replies in 0.25-0.4 s per input. Every public notebook shares that ceiling (0.33-0.36).
The model now works in the background (reasoning on, one conversation per game, Python tests on recent frames) and
writes policy(s), which runs on the CPU at every 0.2 s tick. The 0.360 actor plays menus and whatever the controller
hands over. Mock-tested: test runs return output to the model, the controller installs and plays 148 of 150 ticks.
Smoke eval (eval15, 4 games x 3 min) checks it with the real model before submitting.
