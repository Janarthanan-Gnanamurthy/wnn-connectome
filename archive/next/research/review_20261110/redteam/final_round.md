# final_round - red-team review, lens "the private leaderboard decides" (DRAFT 2, resumed run, 2026-11-10 ~20:30 UTC)

Status: DRAFT 2 (the first run of this reviewer was interrupted at ~16:10; its scripts and outputs in `p2/fr/` were re-read and are reused).
FACT = seen in a file / computed. INFERENCE = my reasoning. Full version follows; this block is the interruption-proof summary.

## 0. Findings so far
1. FACT: three independent sources say MANUAL selection, best score counts, cap 3, one-shot, leader only:
   `docs/rules.md` l.24; site chunk `p1/web/4143-...js` (`submission_ids.slice(0,3)`, "You have already submitted your final
   selection.", endpoints `/final_selections/{submit_final_selection,get_final_selection,has_submitted}`); finals table
   `final_lb(rank, name, best_final_score, best_submission_id)` in `6138-...js`; and the wnn33-only team page (`5022-...js`):
   "Team leader picks the submissions for the final scoring".
2. FACT: the deployed selection page renders ONLY the stub "The selection is closed ..." and the sidebar has no selection entry,
   9 days after the opening date jy447 quoted (Nov 1). The user's two statements (Oct 30 "the best ones get picked!", Nov 7 "the
   platform picks the best leaderboard model by itself") are both consistent with ONE rule = automatic top-K by public score.
   INFERENCE: P(manual up to 3) ~65 %, P(automatic best / top-K) ~30 %, other ~5 %. Not resolvable from files.
3. FACT: under auto-pick the final entry today is the 42.5-46 min int8 zip; the int4 build scored 0.66499 < 0.66505 and cannot be
   picked. The plan's line "make sure the public best is an int4 + new-prelude build" needs a strictly higher public score.
4. FACT (fr/maskrob.out, fr/soup_score.out, H 256 seqs): pretrain-only is worse than the LB-best under EVERY mask and class mix
   (scored -0.0037, unscored -0.0050, all rows -0.0047) -> not a hedge. u = 1.0 fine-tune: scored -0.0014 [-0.0038,+0.0009],
   unscored +0.0021 [+0.0004,+0.0038]. A 50/50 WEIGHT SOUP of the existing u=0.1 and u=1.0 epoch-2 checkpoints (CPU inference
   only): scored -0.0004 [-0.0016,+0.0009], unscored +0.0014 [+0.0005,+0.0022], all rows +0.0011 [+0.0003,+0.0019] = a mask hedge
   that costs nothing to build.
5. FACT (fr/resh.out): rank 105 needs +0.00115 relative to the field for +20 places and +0.0028 for +50. Idiosyncratic
   public->private noise of 0.001 / 0.002 / 0.003 per entry gives a private rank 5-95 % range of 74-143 / 49-209 / 36-293 and
   P(top 50) 0.1 % / 5 % / 11 %, P(top 8) 0 / 0 / 0.1 %.
