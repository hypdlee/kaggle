# run15: exact fork of kozykappa's "GGA LB[0.360]" version 6 (the version that scored 0.360)

Kaggle notebook: juniorak/gga-lb-0-360-6b9302 version 1 (a fresh copy; the first copy, juniorak/gga-lb-0-360, failed in
9.5 s because a version name typed while the save dialog was not open went into the notebook as Jupyter key shortcuts
and turned a markdown cell into code). Made with Copy & Edit from kozykappa/gga-lb-0-360?scriptVersionId=374926957.
Version 6 is the v2 stack (game-area crop, program commit, input feedback fix), the same agent code ozertuu's
"GGA Agent 0.360+" v10 says it incorporates. The difference: ozertuu's notebook (our run12/13/14 base) adds his prebuilt
SGLang + SM120 cache for a faster start; kozykappa's V6 builds the server from the pennyroyal wheelhouse.
Scores of the "same" agent: kozykappa V6 0.360, ozertuu v10 0.351, our fork of ozertuu 0.332. The Data page says
identical resubmissions move 0.001-0.01, so run15 tests whether the serving setup, not the agent, explains the gap.
(kozykappa's later versions: v8 with a thinking coach scored 0.327; source of v8 saved here as kozykappa_gga_lb_0360_latest_v8.ipynb.)
Log check: clean 529 s, model ready 510 s, agent loaded, placeholder written. Submitted 30 Nov 2026 15:20 Malta time with Ankit's yes.

## Result

Public 0.339. kozykappa's own run of the identical notebook scored 0.360: a 0.021 gap for an exact copy.
