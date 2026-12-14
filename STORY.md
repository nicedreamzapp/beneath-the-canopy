# The story

This is the plain-language version, written as a script outline for a video. Every fact in it is in the technical [README](README.md), and every number comes from [metrics.json](metrics.json).

## 1. A forest that isn't empty

![Peeling the forest away](images/04_forest_peel.gif)

From the air, western Amazonia looks like unbroken forest. It isn't. People here dug large geometric ditches into the ground (squares, circles, long straight avenues), and the forest grew back over them. A study in Nature in 2026 found 432 of these earthworks in one lidar survey of 4,497 km², and 396 had never been recorded. Its authors estimate 24,000 to 30,000 across the wider region.

The question for this project: with only free public data and one Mac, can a computer find one of these by itself?

## 2. Lasers through the leaves

NASA hosts airborne lidar flown over Brazilian forest to measure carbon. A plane fires laser pulses down, and a few of them slip through gaps in the leaves and bounce off the dirt. Keep only those ground returns and the trees disappear.

![Canopy, bare ground, relief](images/site1_reveal.png)

Left: the canopy the plane sees. Middle: the bare ground under it. Right: the same ground with the big hills subtracted, so only small bumps and dips remain. A square enclosure appears, with a causeway running away from it. It was already published by researchers in 2023, and the data shows it clearly.

Here is a 6 metre wide slice through the forest at that spot. Green dots are leaves and branches, orange dots are ground. The canopy stands about 31 m tall (95th percentile).

![Side view through the forest](images/site1_slice.png)

![3D view, height stretched 8x](images/site1_3d_spin.gif)

## 3. The flight matters more than the computer

The same patch of forest was flown in 2014 and again in 2018. The 2014 flight recorded a median of 0.72 ground returns per square metre. The 2018 flight recorded 0.16. Processed exactly the same way, here is the same spot from both:

![2014 vs 2018](images/12_2014_vs_2018_fair.png)

Same trees, same ditch. On the sparse flight it is gone. Whether you can see history depends on how many lasers reached the ground.

## 4. Teaching a model what to look for

A vision model from Meta called DINOv2, never trained on archaeology, turns each 320 m patch of terrain into a list of numbers. A small classifier learns from 5 published earthworks which numbers mean "earthwork".

Then the fair test. Those 5 sites are really 2 places, 31 km apart. Hide one whole place, train only on the other, and see if the model still picks out the hidden place's earthworks from the empty forest.

![Leave one place out](images/07_place_holdout_test.png)

It ranks 4 of the 5 above 91.7 to 100% of empty forest patches. It misses the fifth. Good enough to point a person at the right places, not good enough to trust on its own.

## 5. The search

The model then ranked 1,559 patches of new ground: 49 km² in Acre, Rondônia, Pará and Mato Grosso, all at least 5 km from any recorded earthwork.

![Top 30 picks on new ground](images/09_new_ground_top30.jpg)

Most top picks turned out to be modern: straight roads and field edges, crop rows, streams. Two in Pará looked interesting. Every lidar flight over those spots (2012, 2013, 2016 and 2018) was pulled to check them.

![Candidate 1 across four flights](images/10_verify_candidate1.png)

Both shapes show up in all four flights, so they are really in the ground. But the canopy over them is between half a metre and ten metres: cleared farmland, next to field boundaries and dug ponds. Most likely modern. Not a discovery.

## 6. What we actually learned

No new earthwork this round, and that is the honest result. What it did show:

1. Free public lidar plus a free vision model can reveal an ancient earthwork under 31 m of forest on a home computer.
2. Ground return density, not the AI, is the biggest factor in what can be seen.
3. A model trained on 5 examples is a useful ranking tool and a poor judge, and testing it place by place, not site by site, is what shows that.
4. Checking a candidate in every independent flight over the same spot is a cheap, strong way to separate real shapes from noise before anyone gets excited.

Next: more known sites to train on, more ground under real forest, and the same multi-flight check on every lead.

## A note on care

Unprotected archaeological sites get looted, so this project never publishes exact coordinates. Anything promising would go to Brazilian archaeologists (IPHAN and the researchers working in the region), not to the internet.
