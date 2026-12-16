# Beneath the Canopy

### Can a home computer find a lost Amazon city under the trees?

![Peeling the forest away](images/04_forest_peel.gif)

*Watch the forest melt away. What's left is the ground nobody has seen in centuries.*

## Film: The Tallest Trees on Earth

[![The Tallest Trees on Earth](https://img.youtube.com/vi/3gmaXYDsmx0/maxresdefault.jpg)](https://www.youtube.com/watch?v=3gmaXYDsmx0)

A short documentary made from this lidar work, rendered locally on an M5 Mac.

---

## The Amazon is lying to you

Fly over western Brazil and all you see is trees. Endless, unbroken green. Looks like nobody has ever lived there.

That's wrong.

Between roughly 2,600 and 1,200 years ago, people here dug giant shapes into the earth. Perfect squares. Huge circles. Long straight roads running between them. Some are the size of a city block. Then the people left, the forest grew back, and the whole thing vanished under a roof of leaves.

How many are still hiding? A team writing in *Nature* in 2026 flew lasers over a strip of the region and found **432** of these earthworks. **396 of them had never been seen before.** Their best guess for the wider area is somewhere between **24,000 and 30,000.**

So I asked a simple question. With only free public data and one Mac, can I find one of these myself?

## Step 1: Shoot lasers through the leaves

NASA has a library of laser scans flown over the Brazilian rainforest to measure how much carbon the trees hold. A plane fires millions of laser pulses down at the forest. Most bounce off leaves. But a few slip through the gaps and hit the dirt.

Throw away every leaf hit, keep only the ground hits, and the forest disappears.

![Canopy, bare ground, relief](images/site1_reveal.png)

**Left:** what the plane sees, just trees.
**Middle:** the bare ground under the trees.
**Right:** the same ground with the big hills flattened out so only small bumps show.

And there it is. **A perfect square, about 100 meters on a side, with a road running straight out of it.** Hidden under forest so thick you could walk right past it.

This one was already known (researchers recorded it in 2023), which makes it the perfect test. My code found it without being told where to look.

## How deep is it buried?

Here's a single slice straight through the forest at that spot. Every green dot is a laser hitting a leaf or branch. Every orange dot hit the ground.

![Side view through the forest](images/site1_slice.png)

The trees stand about **31 meters tall**, roughly a 10-story building. The ancient ditch is down there in that thin orange line. No wonder nobody saw it from a plane.

Here it is in 3D, with the height stretched 8 times so you can see the ditch:

![3D spin](images/site1_3d_spin.gif)

## The plot twist: the camera matters more than the AI

The same patch of forest was scanned twice, once in **2014** and again in **2018**. Same trees. Same ditch. Same computer, same code.

![2014 vs 2018](images/12_2014_vs_2018_fair.png)

In 2014 the square is crystal clear. In 2018 it's gone.

Why? The 2014 plane got about **0.72 laser hits per square meter** all the way to the ground. The 2018 plane got about **0.16**, nearly five times fewer. Not enough light reached the dirt to draw the picture.

So the most important thing in finding lost history isn't a smarter AI. It's how many lasers make it through the leaves.

## Step 2: Teach a computer what to look for

Now the fun part. I took a free image AI called DINOv2 (made by Meta, never trained on anything archaeological) and showed it the 5 known earthworks in my area. Then I asked it to score every 320 meter patch of forest: does this look like those?

But I wanted a fair test, not a magic trick. Those 5 sites are really just 2 places, about 31 km apart. So I hid an entire place from the AI, trained it only on the other one, and checked whether it could still pick out the hidden place's earthworks from empty forest.

![Hide a whole place](images/07_place_holdout_test.png)

**4 out of 5 times it nailed it**, ranking the hidden earthwork above 91.7 to 100% of plain forest. **It completely missed the fifth.**

That's the honest verdict: great at pointing a human toward the right spots, not good enough to trust on its own.

## Step 3: Go hunting

Then I pointed it at new ground: **49 square kilometers** of forest across four Brazilian states, all at least 5 km from any recorded earthwork. It scored **1,559 patches.** Here are its top 30 picks:

![Top 30 picks](images/09_new_ground_top30.jpg)

Most turned out to be modern. Logging roads. Field edges. Crop rows. Winding streams that curve just like ancient ditches and fool the AI.

But two in the state of Pará looked strange. Rectangles with raised edges.

## Real, or a trick of the data?

Here's a neat trick for testing that. NASA flew over the same spots four times: **2012, 2013, 2016 and 2018.** If a shape is just noise, it won't show up in all four. If it's really in the ground, it will.

![Candidate 1 across four flights](images/10_verify_candidate1.png)

Both shapes showed up in **all four flights.** They're real!

But look at the bottom row. That's the height of the trees on top, and there basically aren't any (less than 10 meters, often under 1). These sit in cleared farmland, right next to straight field edges and round holes that look like dug cattle ponds. Most likely, a farmer made them, not an ancient civilization.

No lost city this time.

## So what did we actually learn?

1. **You really can see through the rainforest from your desk.** Free NASA data plus a free AI revealed an ancient earthwork under a 10-story canopy, on one Mac.
2. **The scan matters more than the AI.** The same ditch is obvious in one flight and invisible in another.
3. **AI is a great bloodhound and a bad judge.** It sniffs out the right places, but a human still has to look.
4. **Check every flight.** Seeing a shape in several separate scans is a cheap way to tell real ground from noise.

## Have others done this?

Yes, and that's worth saying out loud. The team that recorded these 5 earthworks in 2023 found them in these same NASA scans. Other researchers have built automatic geoglyph finders from laser scans (2022). And in 2025 OpenAI ran a public challenge that sent teams with AI hunting through Amazon laser data. This project is one person's honest try at the same question, with every result shown, including the misses.

## One rule we kept

Ancient sites that nobody protects get looted, so this project **never publishes exact locations.** Anything promising goes to Brazilian archaeologists, not the internet.

---

**Want the nerdy version?** Every method, setting and number is in [SCIENCE.md](SCIENCE.md), and every figure on this page comes from code in [code/](code/) that writes [metrics.json](metrics.json).

**Data:** NASA ORNL DAAC laser scans (doi:10.3334/ORNLDAAC/1644) · known earthworks from Peripato et al. 2023, *Science* · regional count from Pärssinen et al. 2026, *Nature*.

**License:** code MIT, text and images CC BY 4.0, credit Matt Macosko. See [LICENSE](LICENSE).
