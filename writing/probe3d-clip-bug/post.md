Vision models can do many tasks on 2D images. A paper called [Probe3D](https://arxiv.org/abs/2404.08636) asks if they are also aware of the 3D world in those images. When I went to its tables to check the scores, two of them looked confusing.

![Scores on the same matching test. CLIP, transformer version: 5.3. CLIP, ConvNeXt version: 19.1.](gap.webp)

Both are scores for a vision model called CLIP, on a matching test called SPair-71k. The two versions are built differently, but both were trained on the same LAION dataset, so such a gap was clearly suspicious. I wanted to find out if a bug in the code caused this score or if CLIP was normally bad.

There was a bug. After fixing it, CLIP's score on SPair-71k went from 4.9 to 28.2, level with another vision model called DINO at 28.5.

~ The 4.9 and 28.2 are for OpenAI's CLIP, which I used for the main tests. The 5.3 in the chart is for LAION CLIP.

## What Probe3D asks

It's easy to match two 2D images just by matching pixels. But for 3D you have to understand which part it corresponds with, taking into account the object's 3D layout. Probe3D says that the 3D awareness of a model can be checked with two questions:

- **Can it understand the 3D structure of the scene?** This means how far away each part is (**depth**) and which way each surface is facing (**surface normals**).
- **Can it represent the same surface consistently across different views?** This is tested with **matching**.

Their claim is that recent models such as DINOv2 can learn depth and surface normals, with Stable Diffusion a close second. They also say that the training behind models such as CLIP "exhibits very poor performance despite its impressive semantic generalization capabilities".

They use pretrained models, and the models are **frozen** throughout the whole test, which means their weights never change. They do not train them on new data, because that would only make them better at the selected datasets.

## How the matching test works

For SPair-71k, it takes two images of different objects of the same kind, such as two cats. The model cuts each photo into small squares called **patches** and describes each patch with a list of numbers.

![Two drawn cats, each covered by a grid of patches. A point is marked on the left ear of the first cat. In the second photo, a blue square on the left ear is a correct match, and a red square near the chin is a wrong one.](matching.webp)

For a marked point in photo 1, it finds the most similar patch in photo 2. It is correct if that patch lands close enough to the correct point. A score of 5.3 means about 5 out of 100 points were matched correctly.

## The bug

In CLIP's transformer version, every patch in the image should look at all the other patches of the image to get a clear idea of its surroundings. This step is called **attention**, and I explained it in [my last article](https://farabi-csedu.github.io/writing/vision-transformer-layers/#one-patch-is-not-enough). It happens inside each transformer block.

But in the `clip.py` file of their GitHub repository, there is a mistake when passing the images to a transformer block.

Images go through the model in groups called **batches**. Say a batch has 4 photos with 196 patches each. We can think of it as a table, with one row for each photo and one column for each patch position.

![Two copies of a table with four photos as rows and 196 patches as columns. On the left, what CLIP needs: the whole row of photo 1 is highlighted. On the right, what the code did: the column of patch 2 is highlighted, across all four photos.](axes.webp)

The block has to know which side is the photos and which side is the patches. In `open_clip` 2.23.0, the library Probe3D uses, the data should come as patches × photos × numbers. But Probe3D has it as photos × patches × numbers, and [passes it to the block](https://github.com/mbanani/probe3d/blob/main/evals/models/clip.py#L80) as it is:

```python
x = blk(x)
```

Hence, when one patch of the image was supposed to see all other patches of the same image, it instead looks at the patch at the same position in all the other images, which is clearly flawed.

![What one patch can look at, for two photos. In the released code, it sees only itself and the patch at the same position in photo 2. After the fix, it sees every patch of photo 1 and nothing in photo 2.](attention.webp)

~ The patch we follow has a black outline. Everything it can look at is orange.

The code doesn't crash, because a block accepts any number of photos and patches. It just reads our 4 photos with 196 patches as 196 photos with 4 patches, and the score comes out low. The ConvNeXt version of CLIP runs from a different file without these blocks, so it doesn't have this bug.

So the code should be rewritten as:

```python
x = x.permute(1, 0, 2)  # swap
x = blk(x)
x = x.permute(1, 0, 2)  # swap back
```

## How I checked the bug

I rebuilt Probe3D's CLIP loop in my notebook. I put four photos in one batch, changed one patch in photo 1, and counted which patches changed in the output.

| Patches changed in | Photo 1 | Photo 2 | Photo 3 | Photo 4 |
|---|---|---|---|---|
| With the bug | 1 | 1 | 1 | 1 |
| After the fix | 196 | 0 | 0 | 0 |

With the bug, the patch at the same position changed in all four photos. After the fix, all 196 patches of photo 1 changed and the other three photos stayed the same.

The bug does two things at once: the photos get mixed, and each patch can't see the rest of its own photo. To see which one matters more, I ran a small extra test on 360 of the 3,600 SPair-71k pairs. I ran each photo alone through the buggy code, so the two photos can't mix.

![Scores on 360 pairs. Bug with two photos together: 3.9. Bug with one photo at a time: 5.0. Fixed: 30.2.](alone.webp)

That only raised the score from 3.9 to 5.0, and the fix raised it to 30.2. So CLIP fails mainly because each patch can't see the rest of its own photo.

## What changed after the fix

I ran three matching tests, and two tests for depth and surface normals.

![Scores with the released code, after the fix, and for DINO. SPair-71k: 4.9, 28.2, 28.5. PF-WILLOW: 9.2, 37.4, 41.3. ScanNet: 7.5, 14.0, 27.7. Depth, rescaled score: 32.4, 51.8, 55.4. Surface normals: 12.1, 27.4, 30.8.](results.webp)

**Matching.** With this fix, we see a very good amount of growth in CLIP's performance on SPair-71k (about 6 times) and PF-WILLOW (about 4 times). PF-WILLOW is not in Probe3D, I added it as an extra check. LAION CLIP's best score on SPair-71k also went from 5.3 to 24.7.

On ScanNet, CLIP's score nearly doubled, but DINO still scores about twice as high. I had set a target before each test, and for matching the fixed score had to be more than double the released one. ScanNet is the only one of the five tests that missed its target.

~ Probe3D takes features from four layers. On SPair-71k, the 4.9 is from the second one and the 28.2 is from the third. At the third layer alone, the score went from 4.1 to 28.2.

**Depth and surface normals.** For these, a small extra network called a probe is trained on top of the frozen features. I tested them on NAVI, as they load the same CLIP file. I trained Probe3D's probe on each model three times. For training, it uses every 4th photo, which is 2,024 photos, and I tested it on 555 photos of 34 objects. For depth, each prediction is first rescaled to fit the true depth, and then scored. The fix closed 84% of the gap to DINO on depth (85% on the plain score, without rescaling) and 82% on surface normals. Though, DINO is still ahead on both.

## What the results mean

The bug caused much of CLIP's poor performance in these tests. After the fix, CLIP is level with DINO on SPair-71k and much closer on PF-WILLOW, depth and surface normals. DINO is still far ahead on ScanNet, so the fix does not make CLIP as good as DINO in general.

With the bug still in, my SPair-71k and ScanNet scores for CLIP match the paper's printed ones to within 0.3 points. So the paper's matching scores probably came from code with the same bug, but only the authors can confirm that.

In the case of depth and surface normals, we found that the paper's given table and the released code's numbers do not all match. We fixed the released code's bug and reran the experiment, which showed us that CLIP scored higher than it did with the released code.

A good CLIP score on SPair-71k is not new. [Walmer et al.](https://arxiv.org/abs/2212.03862) already reported 30.7 for CLIP and 28.3 for DINO, with a different test setup. What this adds is the reason CLIP scored so low with Probe3D's code.

I tested only ViT-B/16 models, and I did not test depth and normals on NYU, the other dataset in the paper.

## Links

- This article as a PDF: [probe3d-clip-bug.pdf](probe3d-clip-bug.pdf)
- Paper: [Probing the 3D Awareness of Visual Foundation Models](https://arxiv.org/abs/2404.08636)
- Original code: [mbanani/probe3d](https://github.com/mbanani/probe3d)
- Fixed code: [Fixing-CLIP-Performance-on-Probe-3D](https://github.com/faaraabii/Fixing-CLIP-Performance-on-Probe-3D)
