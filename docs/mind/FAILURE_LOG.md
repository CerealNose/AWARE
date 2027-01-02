# Failure log

**1. Equal gain and harm: nothing was learned.** With energy of +1 and -1, 60 updates left the agent at random. Eating blindly earned nothing on average, so approaching berries was never rewarded. Harm was reduced to half a unit. The cost of this change is that eating blindly now earns about 18 units.

**2. It foraged but never learned which berry was good.** Three development runs levelled off at 17 to 18 units with good choices at 50%. Outcome loss stuck at 0.50. That figure is what the loss gives an agent that knows *when* it will eat but has no idea *what* will happen. Changing how taste is sensed did not cure it.

**3. A quick test of wiring was uninformative.** Ten small supervised variants (skip connections, gating, longer memory) all stayed at chance after 120 to 160 updates. A larger batch later made the same plain network succeed, so the test was too short to separate them.

**4. A wrong statement in the first protocol.** The first version said "no prediction" had only been run in versions that did not work. By then a run was reaching 27 units. It was found before any validation run and the protocol was replaced.

**5. Development weights were not saved.** The sweep recorded settings and scores only. Validation runs save a checkpoint every 50 updates.

**6. Running four at once saved no time.** Each took about four times as long. The GPU was the limit.

**7. The first validation launch stopped after 25 minutes.** Continuing to train a core that had just been measured fails on the GPU, because measuring leaves it in evaluation mode. The rehearsal ran on a processor, where this does not matter. One line in `learn.py` was changed after the protocol was committed. It has no effect on training from the start, since the network has no parts that behave differently in the two modes. Seed 1 of the four principal configurations was trained again from the beginning. Their training curves had been seen (33.7 to 42.6 units at the end); no test had been scored.

**8. The prediction criterion was thought to be set too high (wrong: see 13).** H2a asks for meal outcomes called right 80% of the time on shared lives, balanced over good and bad. A perfect memory of the last meal reaches only 76.2% there, because it must guess at the first meal of a life and is always wrong at the first meal after an unannounced change (`tools/prediction_reference.py`). This was not checked before the criterion was fixed. It was found after seed 1 was scored (73% to 78%). The criterion stays as written. A configuration that misses it is reported as a fail, and is then not "validated" under the fixed rule. The comparison with 76.2% is reported beside it and labelled as added afterwards.

**9. The forgetting test may not involve learning a second skill.** In seed 1, no configuration learned the mirrored world in 60 updates (energy stayed near 0). H8 then measures damage from interfering training, not a trade between two learned skills.

**10. Four runs at once overfilled the graphics card.** Together they needed more than its 12 GB and kept swapping, made worse by a language test on the same card. Speed fell until 50 updates took about 11 minutes instead of about 70 seconds. At 19:35 the runs were restarted one at a time. Finished runs were kept; partly trained ones, none of them scored, began again. The first repeated checkpoint gave the same figures as before. Wall-clock times from the earlier period are not used.

**11. No configuration was validated.** All four missed H2a. The rest of the criteria are reported as they came out.

**12. Vetoing harmful moves made things worse.** Each core was barred from moves that it predicted would harm it. Energy fell in every configuration, most of all in standard (32.5 to 18.7). Its predictions are not reliable for moves it would not have made.

**13. Entry 8 was wrong: 80% can be reached.** The 76.2% reference guesses at random at the first meal of a life and uses only the last meal. It is not a limit. The same rule expecting harm at a first meal scores 80.7%. An observer who knows every rule, including when the change can happen, scores 87.3%, or 92.3% if it leans towards expecting harm (`tools/prediction_ceiling.py`). Harmful meals are about 10% of meals but half of the measure, so leaning towards harm raises the score. The cores missed a mark that was open to them. The stage 1 fail is unchanged.

**14. Stage 1 references were not on the same lives.** The results page said the four reference predictors were scored on the same lives as the cores. They were scored on other lives of the same kind (seeds 750,001 to 750,005), made on a processor. The wording is corrected. Stage 1b scores its references on the identical lives.

**15. Stage 1b version A missed the mark again.** Longer training alone gave 78.8%, below 80%.

**16. Version B passed without ranking meals any better.** AUC did not change and probability errors grew. The pass comes from calling harm more often. It is a pass under the fixed rule and not evidence that B knows more.

**17. The memory test (H7) did not measure memory alone.** After 50 empty steps the stage 1b cores ranked the good berry first only 1% (A) and 3% (B) of the time. It first looked like forgetting. It is not: with the same stretch placed before step 60, when no swap is possible, they score 99% or more. Training swaps the rule once between steps 60 and 139, the test holds it fixed, and the cores bet on the swap. The test should have taken the training timing into account. Its recorded result is unchanged.

**18. Stage 3b practice run 1 failed the rule-change mark.** With old meals counting half after 8 visits, 52.5% of first meals were right 16 visits after a reversal. The counting rule read the same facts almost perfectly.

**19. A wrong explanation of 18.** Reversing rules during training (run 2) did not help: 50.2%. The cause found next was in the facts themselves. A visit holds about seven good meals for each harmful one, so slowly halved counts still showed both berries as good.

**20. The half-life was then tuned on practice data.** Halving every 2 visits met the mark in practice (84.5%) and in the scored run (84.8%). It is engineered forgetting, chosen by hand, and says nothing about learned forgetting.

**21. One re-measured figure in 330 did not agree.** A difference in the sixth decimal place of a starting state changed one action, and the shared random stream carried it to other places. Single lives are not reproducible across implementations.

**22. Stage 3e stopped before anything was built.** On noisy, brief visits with changes on a regular timetable, one forgetting speed (half-life 4 visits) came within 6.8 points of each condition's best; the stop rule was 8. The rule compared only fixed speeds, so it could not say what a rule that changed speed within a life might gain.

**23. Stage 3f stopped at its check.** With changes at unpredictable times, an exact observer that could only forget beat the best single half-life by 4.8 points (4.1 on the changing conditions); the stop rule was 8. The planned learned rule would very likely have missed its own 5-point pass mark. [Both records](STOPS_3E_3F.md).

**24. Place memory added nothing once both memories ran together.** In the scored round, facts only did as well as both (84.9% against 84.6% on returns, 84.7% against 84.7% at new places). The risk was noted before practice. A region's facts already cover a place seen before.

**25. The chooser did harm after a rule reversal.** It prefers a place's old meals, so in visits 13 to 16 after the reversal, returns were right 37.0% of the time with both memories and 84.0% with facts only. Stated before scoring, reported without a pass mark and not changed. [Results](RESULTS_TOGETHER.md).

**26. No test built the program's window.** A layout edit left an indentation error that stopped the program opening, and every test still passed; only the screenshot run caught it. A test that opens the window on every page was added. An earlier screenshot run had shown a sentence that stopped being true once the agent visits places (that the good berry can change without warning), corrected before anything was published.

**27. A new chooser for places that break their region's rule failed in practice.** It came with slower forgetting, and missed three of six marks: 66.3% on returns, 59.2% at new places, and +14.9 points after a reversal where +20 was needed. It was not scored or retuned. A plain rule reading the same memory was right 98.8% on returns, so the loss is in turning the memory into a starting state. [Results](RESULTS_CHOOSER.md).

**28. A setting was chosen from a simulation that left out the trained reader.** Half-life 8 was proposed because counting alone said new places needed it. With the reader, new places did worse (59.2% against 67.2% at half-life 2, on the same practice lives). The plan noted the risk, and it was not tested before the setting was proposed.

**29. Two table columns were cut off on Windows** in published screenshots: the network's weight counts and the claim numbers of stage 1. Both were given fixed widths. The longest text in the "Needed" column is still shortened.

**30. One retrained reader fell short where there are no odd places.** Network 12's got 75.1% of first meals right at new places there, against 85.7% with its earlier reader, and 82.7% with odd places. The stop rule applied to network 11's reader, which passed. Network 12's was kept and reported.

**31. The pass in the second try is narrow.** At new places the mean was 80.7% where 80% was needed. Three of five networks were below 80% there, and without network 15 the other four average 78.5%. [Results](RESULTS_CHOOSER2.md).

**32. The check that the graphics card is free looked at the wrong card.** It reads the card `nvidia-smi` lists first, the RTX 4060, while the work ran on the RTX 3060. The load of the RTX 3060 before the retraining, practice and scored runs of the second try was not recorded. It is not fixed yet.

**33. Stage 4 stopped at its first check.** Given true knowledge of each move's result and of the way to a good berry in view, the stage 1b agent gained 2.0% in energy at best, where 10% was needed to go on. A version of the helpers added afterwards, with no ban on harmful moves, gained 8.4%. No planner was built. [Results](RESULTS_4.md).

**34. Entry 12 gave too narrow a cause.** It put the harm done by vetoing down to unreliable predictions. In the training world, version B forbidden to take harmful moves, with no forbidding ever wrong, also lost energy: 10.9%, against a gain of 2.4% without the ban. Entry 12's figures are unchanged.

**35. The card check in stage 4b did not see the card either.** It was written to look for the RTX 3060 by name, but `nvidia-smi` listed only the RTX 4060 that evening, so it found no line to judge and let the run start. The training ran on the RTX 3060, as PyTorch reported. That card's load before the run was not recorded. It is not fixed yet: a check that cannot see its card should stop.

**36. Stage 4b stopped at its first check.** Walls were added so that the way to a berry would matter. The helper with true knowledge gained 5.8% with straight walls and 7.6% with corners, where 10% was needed; in the open valley it had gained 8.4%, over five networks against one here. The guess that these walls would give looking ahead more to do was not borne out. No planner was built. [Results](RESULTS_4B.md).

**37. The planned fix for the card check would not have worked.** Stage 3h's plan was to read the card's free memory through PyTorch. Under Windows that reading leaves out other programs: with 6 GB held by a second process it showed 1.0 GB and let the run start. The stage 3h program now uses Windows' own counter, and stops if it cannot tell. Earlier stage programs keep the check of entries 32 and 35.

**38. A rehearsal played the scored round's lives.** The tiny run-through before stage 3h's training used the scoring seeds (7,100,000 onward), with untrained networks. Nothing was chosen from it. Scoring moved to 7,200,000 before the protocol was published, and the rehearsal now has seeds of its own.

**39. Stage 3h passed, with weak spots outside its training setting.** In the larger valley a hand-written rule reading the map earned 10.6% more than the trained map agents. With two rule changes one network of five earned 8.5% less than its twin, and the interval for the five includes zero. No pass mark applied to either, and neither cause was tested. [Results](RESULTS_3H.md).
