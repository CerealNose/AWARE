# Failure log

**1. Equal gain and harm: nothing was learned.** With energy of +1 and -1, 60 updates left the agent at random. Eating blindly earned nothing on average, so approaching berries was never rewarded. Harm was reduced to half a unit. The cost of this change is that eating blindly now earns about 18 units.

**2. It foraged but never learned which berry was good.** Three development runs levelled off at 17 to 18 units with good choices at 50%. Outcome loss stuck at 0.50. That figure is what the loss gives an agent that knows *when* it will eat but has no idea *what* will happen. Changing how taste is sensed did not cure it.

**3. A quick test of wiring was uninformative.** Ten small supervised variants (skip connections, gating, longer memory) all stayed at chance after 120 to 160 updates. A larger batch later made the same plain network succeed, so the test was too short to separate them.

**4. A wrong statement in the first protocol.** The first version said "no prediction" had only been run in versions that did not work. By then a run was reaching 27 units. It was found before any validation run and the protocol was replaced.

**5. Development weights were not saved.** The sweep recorded settings and scores only. Validation runs save a checkpoint every 50 updates.

**6. Running four at once saved no time.** Each took about four times as long. The GPU was the limit.

**7. The first validation launch stopped after 25 minutes.** Continuing to train a core that had just been measured fails on the GPU, because measuring leaves it in evaluation mode. The rehearsal ran on a processor, where this does not matter. One line in `learn.py` was changed after the protocol was committed. It has no effect on training from the start, since the network has no parts that behave differently in the two modes. Seed 1 of the four principal configurations was trained again from the beginning. Their training curves had been seen (33.7 to 42.6 units at the end); no test had been scored.
