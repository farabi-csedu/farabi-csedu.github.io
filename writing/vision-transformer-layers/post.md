![Two plain squares side by side: one gray-blue, one brown.](two-colors.webp)

Let us start with a little game.

There are two squares above. Can you tell by seeing the above pictures, which one is ship or not.

You probably said ship for the blue one. Blue means water, and water means boats.

![The two photos behind the squares: a white speedboat on blue water, and a yellow and brown boat sitting on land.](two-boats.webp)

Well, they are both boats. The brown one is just sitting on land. The dataset labels them both under "ship".

I gave the same two photos to an AI model that had already learned from millions of pictures. Then I checked what the model could tell at the very first step of its guessing. The boat on the water came out as a ship. The one on land came out as a truck.

I repeated this experiment with 5000 photos which led to this result. At the first step about 28 photos out of 100 came out right. Manually guessing one class always would get about 10, so the first step knows something, but it’s mostly inaccurate. At the last step, it guessed 94 photos out of 100 correctly.

The model has twelve steps after that first one, and I expected it to improve a little at each. It didn't. Most of the improvement came in the first four.

What is it working out so early, and what is left for the other eight? To answer that, we need to go back to before the first step, when a photo is only a grid of numbers. If you've never studied machine learning, that's a good place to start.

If you already know how Vision Transformers work, I urge you to go straight to the linear probe part: [How do you ask a model a question?](#how-do-you-ask-a-model-a-question) Just remember that layer 0 here means the patch tokens before any block, and layers 1 to 12 are the outputs of the twelve blocks.

## What a computer sees

![The boat on land, 32 × 32 pixels, with one pixel marked. That pixel is light brown: red 211, green 169, blue 117.](pixels.webp)

Zoom in on the boat on land and it breaks up into small squares called pixels. This photo is 32 pixels wide and 32 pixels tall. The computer stores three numbers for a pixel from 0 to 255 in three classes, Red, Green and Blue. The pixel marked here is 211, 169, 117.

That makes 32 × 32 × 3 = 3,072 numbers for one image. Nobody can guess the class boat from only using those numbers sadly.

## Making a guess from the numbers

It’s hard to think about 3,072 numbers, so let us just blend the whole image into one color.

![Each photo turned into its average color. Boat on water: gray-blue, red 147, green 159, blue 170. Boat on land: brown, red 141, green 129, blue 115.](average-colors.webp)

These are the two squares from the beginning. With only one color to go on, it’s very normal for one to classify the blue one as a ship and the brown one not a ship.

We can write that intuition as a rule: take the blue number and subtract the red. If the answer is above zero, say "ship".

| Photo | Average red | Average blue | Blue − red | Guess |
|---|---|---|---|---|
| Boat on water | 147 | 170 | +23 | ship |
| Boat on land | 141 | 115 | −26 | not a ship |

According to the rule, the first picture is a ship but the second picture isn’t.

Choosing an answer from a fixed list is called **classification**. Our rule had two choices. In this article there are ten choices, including ship, truck, cat and frog. The share of photos one gets right out of all the photos they were tested on is called **accuracy**. If you said "ship" for every photo, you'd be right about 10% of the time because one photo out of every ten is a ship.

## From one rule to a layer

Our rule was "blue minus red". Here is another way to write it, using the ship on water:

| Color | Value | Multiply by | Result |
|---|---|---|---|
| Red | 147 | −1 | −147 |
| Green | 159 | 0 | 0 |
| Blue | 170 | +1 | +170 |
| **Total** |  |  | **+23** |

We get the same +23 as before. The numbers in the "multiply by" column are called **weights** in the general case. Each one says how much a color counts, and in which direction. Blue has a weight of +1, so more blue pushes the total up, toward "ship". Red has −1, so more red pushes it down. Green has 0, so the rule ignores it.

If we swapped the weights of red and blue, the same rule would look for reddish photos instead. The calculation stays the same, and the weights decide what it looks for.

A **layer** takes many of these weights all at once, applying them to the color values. The layer then creates a set of numbers. The next layer repeats this process with the set, adding a tiny extra step in between. I selected our three weights by hand. A real model has millions of weights. That model finds the weights by guessing and then tweaking the weights a bit in the right direction after each mistake. This process is called **training**.

Could training fix our rule by finding better weights? No. Imagine a brown truck whose average color is the same as our brown boat's. The rule would get the same three numbers for both, so it would give both the same answer, whatever the weights are.

The problem is what we gave it. When we turned the photo into one color, we lost the shape of the boat. To do better, a model has to look at the parts of a picture and remember how they fit together.

## Cutting the photo into patches

The model in this article is a **Vision Transformer**, in short ViT. It was trained on about 14 million photos, each resized to 224 × 224 pixels, so I first enlarged our 32 × 32 photo to that size. Enlarging adds no new detail, hence the boat looks blurry. The model then cuts the whole photo into small little squares called **patches**, 14 across and 14 down. That makes 196.

![The photo enlarged to 224 × 224, then cut by a grid into 14 × 14 = 196 patches. One patch, 16 × 16 pixels, is pulled out: a plain light brown square.](patches.webp)

Why not work with the pixels directly? Because the model compares every piece of the photo with every other piece. The enlarged photo has 50,176 pixels, which would mean about 2.5 billion comparisons. With 196 patches, it's about 38,000.

We read a sentence as a row of words one by one. Similarly, a transformer reads everything as a row of tokens, and each token is a list of numbers representing the patch. Transformers were first built for text, where a token is a piece of word/subword. For a photo, each patch becomes a token.

To turn a patch into a token, the model asks 768 questions about it. How blueish is it? Is it dark at the top? Is there an edge? Each answer is presented as one number, and the list of 768 answers is called the **patch embedding**.

Each question works like the boat rule: multiply by weights and add. All the model learned is which questions to ask effectively to get the best answers which represent the patch well.

Cutting up a photo loses track of where each piece belongs. So the model has another list of 768 numbers for each of the 196 positions, called a **position embedding**, which gets added to the patch embedding. The result is the token: what the patch looks like, and where it was.

## One patch is not enough

![Three views of the same spot: one plain light brown patch, the patch with its neighbors, and the whole photo with the patch marked on the side of the cabin.](one-patch.webp)

Look at the patch on the left. Is it a boat, a wall or a loaf of bread? You can't tell, because all three of their average colors are the same, and neither can the model. Now look at the patches around it. There's a window above and a dark edge below. In the whole photo, it's part of the side of a cabin.

The patch didn't change. You understood it better by looking at what surrounds it. A Vision Transformer does something similar.

Read these two sentences:

"He went to the Central **Bank** "

"He sat by the river **bank.**"

The word is the same, but you imagined two different things. *Central* told you which bank it was in the first, and *river* told you in the second.

Patches have the same problem. A brown patch could be a cabin, a tree trunk or a wooden table, and you need the patches around it to know. The step that lets a token use the other tokens is called **attention**.

Take the cabin's token. It compares itself with every token in the photo and gives each one a share of its attention. The shares add up to 100%. They might look like this:

- window: 50%
- hull: 30%
- the cabin itself: 15%
- all the sky patches together: 5%

The cabin's token then takes in information from the other regions of the image, in those amounts: a lot from the window, some from the hull, almost nothing from the sky because it doesn't need to.

Before, the token only described a brown patch. Now it describes a brown patch next to a window and above a hull. That sounds much more like a cabin.

Every token does this at the same time.

The importance given to each token are weights, like the −1, 0 and +1 from earlier. The difference is that we picked ours once and used them on every photo. In attention, every patch gets its own list of importance, and the model works them out again for each new photo.

This is the short version. To see how the shares are calculated, watch 3Blue1Brown's [Attention in transformers, step-by-step](https://www.3blue1brown.com/lessons/attention).

## A token for the whole photo

We now have 196 tokens for the whole photo, each about one small square. To name the photo, it helps to have one place that can summarize the 196 tokens of the image. So the model adds one more token, called **CLS**, short for "classification".

CLS doesn't belong to any patch. It starts out the same for every photo, knowing nothing about the one in front of it. Then, through attention, it collects information from the patches. During training, the model had to name each picture using this token, so it learned to gather what matters there.

## Twelve rounds

![The photo becomes patches, and the patches plus the CLS token become 197 tokens at layer 0. Block 1 turns them into layer 1, block 2 into layer 2, and so on until block 12 gives layer 12. Each token is drawn as a small grid of colored squares.](twelve-blocks.webp)

~ Each small grid is one token, showing 16 of its 768 numbers. Green is above zero, purple is below, and darker means further from zero.

Each **block** does two things. Firstly attention, where every token gathers information from the others by comparing itself with them. Then each token goes through a small network of the block’s own, which works on what it just gathered. This model has twelve blocks, one after another. After the first, the cabin patch knows something about its surroundings. In the second, it looks at patches that have also learned about theirs.

These are the twelve steps mentioned at the beginning of the article. From here, **layer 0** means the tokens before any block, and **layer 1** to **layer 12** mean what comes out of each block, which gives us thirteen places where we can stop and ask the model: can you already tell this is a boat? To ask that question, we need a tool, which leads us to our next section.

## How do you ask a model a question?

A doctor can't see a fever, so they use a thermometer. It gives a reading, and it doesn't change the patient.

We have a similar problem. After each block, all we can see is a list of numbers. The model doesn't stop to tell us what it thinks the photo is. It just passes the numbers to the next block.

So we have to make the guess ourselves using the numbers that come out of each layer. If we can classify the photo from those, the information must already be there. If we can't, it's either missing or still too hard to read.

The tool that makes this guess is called a **linear probe**. Like the thermometer, it takes a reading and leaves the model unchanged. "Linear" means that all it does is multiply by weights and add up.

The probe is a tiny neural network with a single layer.

![A probe: 768 numbers from the CLS token on the left, ten classes on the right, and a line from every number to every class. Every line is one weight. The lines into ship are orange, and ship has the highest score, so it is the guess.](probe.webp)

On the left are the 768 numbers from the CLS token. On the right are the ten choices. Every number is connected to every choice by a line, and each line is a different weight.

Follow the orange lines. Each number is multiplied by the weight on its line, and the results are added up at "ship". That total is the ship score. The other nine choices get their scores the same way, each through its own lines. The highest score is the guess.

![A probe is attached to every layer of the frozen model. Probe 0 reads the average of the patches and says truck. Probes 1 and 2 read the CLS token and say horse. Probe 12 says ship. The probes are the only part that was trained.](probes-on-layers.webp)

In our setup, every layer has its own probe. So each probe from 1 to 12 can read the CLS token which came out of its layer except the layer 0’s probe which sees the average of the patches.

## Freezing the model

Before any probe was trained, I **froze** the model. It has about 85.8 million weights, and I locked all of them so that no training could affect those weights. Otherwise the model would start learning our ten choices during the experiment and we'd be measuring what I had just taught it. We want to know what it already knows from when it was trained.

A probe has about 7,700 weights and those weights are the only ones that were trained, nothing else.

## Why keep the probe so simple?

I could have used a bigger or deeper network as the probe and it would probably have scored higher. But the problem with a deeper network is that the network itself could start learning how to recognize the boats, then we wouldn’t know who did the work, the transformer block or the probe.

A single layer can't do much on its own. At layer 0, it gets only 28 photos right out of 100. At layer 12, the same kind of probe gets 94. The probe didn't get any smarter, so the difference comes from the numbers it was given.

## What the thirteen probes said

At the start, I stopped the model at its first step before any block and the ship on land came out as a truck. That was probe 0. Here is what all thirteen said:

![What each layer’s probe called the boat on land. Layer 0: truck. Layers 1 and 2: horse. Layers 3 to 10: truck. Layers 11 and 12: ship.](boat-guesses.webp)

Two called it a horse. Most called it a truck. Only the last two got it right.

That is only one photo of a boat and no water. To see what each layer learns in general, we need all 5,000 of our test set.

## The photos

The photos come from CIFAR-10, a public set of 60,000 pictures. Each one belongs to one of ten classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship or truck. Our two boats are from this set.

To keep our experiment quick, I only picked a small subset of 2000 photos at random to train the probes and another 5000 to test them. Both sets are distinct and they never overlap, because if I test a probe on photos it had already seen during training, it could score well just by remembering that. This is called **Data Leakage**. Using new photos tests whether the probe has learned something that generalizes beyond the ones it saw.

The purpose of all this is to answer one question for each layer: using only the numbers that come out of it, can we tell what's in the photo?

Every photo in CIFAR-10 comes with its correct class, so we can check. During training, the probe sees a block's output, guesses a class, and compares its guess with the correct one. When it's wrong, it adjusts its weights. During the test, it only guesses, and we count how many it gets right.

If a probe gets many right, that layer's numbers already hold what you need to recognize the photo. If it gets few right, the information is either missing or still too hard to read.

## The model

I didn't train the Vision Transformer myself. Google did it on about 14 million pictures sorted into roughly 21,800 categories, and anyone can download it. It's called `google/vit-base-patch16-224-in21k`. It takes photos of 224 × 224 pixels, cuts them into patches of 16 × 16 pixels, and was trained on ImageNet-21k, a large dataset of images.

## Run the model once, save everything

A probe is never shown the photo, it is only shown the 768 numbers that come out of a block, mainly the CLS token which summarizes the picture of all other patches at that layer. Hence, the photo has to go through the transformer before a probe can start learning from it.

The probe goes through the 2,000 training photos 30 times and then it uses 5,000 more for the test. One run through the Vision Transformer gives the numbers for all thirteen layers, so the probes can share it. If I ran the transformer again every time, that would be 30 × 2,000 + 5,000 = 65,000 runs. I did the whole thing three times, each time with thirteen new probes, which would make it 195,000 runs of a model with 85.8 million weights.

The model is frozen, so the same photo would give the same output twice as there’s no updating. So it doesn’t make sense to run the whole thing again and again.

So I ran each of the 7,000 photos through the model once. On the way, I saved the CLS token that came out of each of the twelve blocks, plus the average of the patches from before the first block. That's layers 0 to 12. These saved numbers are called **features**, and saving them to use again is called **caching**.

From then on, I only trained the probes. Each one read the saved features of its own layer, and with just 7,690 weights, it took very little work to train. All the features together are about 70 million numbers, or around 140 MB.

This only works because the model is frozen. If its weights were changing, the blocks would give different outputs, and the saved ones would be out of date.

## The experiment in three steps

![The experiment. 1: pick 2,000 photos to train the probes and 5,000 to test them. 2: run each photo once through the frozen ViT and save every layer, 768 numbers per photo. 3: train and test probes 0 to 12, repeated 3 times.](three-steps.webp)

If you don't read code, you can skip the gray boxes. The sentence above each one says what it does.

**Step 1.** Download the model and freeze it.

```python
vit = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")

for p in vit.parameters():
    p.requires_grad = False
```

**Step 2.** Run each photo through the model and keep the CLS token from every layer. At layer 0, keep the average of the patches instead.

```python
out = vit(pixel_values=photos, output_hidden_states=True)
layers = torch.stack(out.hidden_states)   # layer 0 to layer 12

features = layers[:, :, 0]                # the CLS token
features[0] = layers[0, :, 1:].mean(1)    # layer 0: averaging the patches
```

**Step 3.** Train a new probe on each layer, then test it on the 5,000 new photos.

```python
for layer in range(13):
    probe = nn.Linear(768, 10)
    train(probe, X_train[layer], y_train)
    print(layer, accuracy(probe, X_test[layer], y_test))
```

`train` and `accuracy` are short functions of mine. The full code is in the [notebook](https://github.com/FarabiOnAMission/ML-Projects/tree/main/CV/ViT-Linear_Probing).

## Was it luck?

A probe is initialized with random weights, so its score changes a little each time you train it. The number that controls the randomness of weights which we initialized with is called a **seed**. I ran step 3 with three seeds, using the same photos each time. At layer 0, the scores were 28.4%, 27.9% and 28.2%. They gave close results each time so it can’t be described as random luck. From here on, we will use average scores of each probe.

## What I found

We now have thirteen probes, one for each layer, all tested on the same 5,000 photos. So we can go back to the question from the start: what is the model working out so early, and what is left for the other eight blocks?

We'll answer it in three steps:

1. How many photos does each layer get right?
2. Would a model that was never trained do just as well?
3. Which photos does each layer get wrong? For example, does it mix up a cat with a dog, or a cat with a truck?

## Halfway there by layer 4?

After all the thirteen probes finish training, each one is tested on the test set. It gets the 5,000 test images it never saw during training and it has to classify each image according to its class. The only difference between the probes is which layer the numbers come from. If one probe scores higher than another probe, its layer makes the photos easier for the probe to recognize.

Let us start with the two ends. Probe 0 was trained on the numbers from layer 0, which haven't gone through any of the twelve blocks yet. It guesses 28 photos out of 100 correctly. Probe 12 was trained on the numbers that come out of the last block. It guesses 94.

Before you scroll, guess: how many photos does probe 4 get right?

![A chart of accuracy by layer with only two points filled in: 28% at layer 0 and 94% at layer 12. A question mark sits between them. A dashed line marks guessing, at 10%.](guess-layer-4.webp)

If every block helped equally, probe 4 would get about 50. But surprisingly, it gets 70.

![Accuracy by layer. It climbs fast from 28% at layer 0 to 70% at layer 4, then slowly to 94% at layer 12. At layer 4 it is 20 points ahead of a dashed line showing the expected steady climb.](accuracy-by-layer.webp)

The orange dot in this graph represents the performance of each block. The first dot represents the accuracy of layer 0 and the next dot is the first block’s and so on.

If we follow the line, it starts at 28 photos out of 100. Four blocks later, it’s at 70. That’s 42 more photos, about 10 more per block. Then it slows down, from layer 4 to layer 12, the score goes from 70 to 94. That's only 24 photos in 8 layers which is 3 per block.

So the first four blocks did most of the work, even though they are only one third of the model.

## Is it the training, or just the size?

Another guess might be that the training doesn’t matter and any network this big might just score well. So to test this, I built a second network with the same twelve blocks with random weights. It was never trained on a corpus of images.

Then I repeated the whole experiment on it. I froze it, ran the same 2,000 training photos through it and saved the 768 numbers that came out at each layer. I trained thirteen new probes on those numbers and tested them on the same 5,000 photos.

The probes are trained both times. The only thing that changes is the network that gives them their numbers: one has learned from 14 million pictures, the other has learned nothing. So if the scores are different, the network's training is the reason.

![Accuracy by layer for two networks. The trained model climbs from 28% to 94%. The one with random weights stays almost flat and ends at 31%.](trained-or-random.webp)

The random network gets 25 photos out of 100 at layer 0. From layer 1 to layer 12, it stays between about 30 and 32. It shows almost no gain during the 12 blocks.

On the other hand, the trained network starts at 28 and increases its accuracy layer by layer eventually finishing at 94.

## Layer 0 plays our color game

Remember the two colored squares from the start? You had to guess the photo from its average color. Layer 0 is in almost the same position. Its probe reads the average of all 196 patches, so it can't tell where anything was in the photo. Most of what's left is color.

From here on, the numbers come from the first seed only. Here are six ships it got right, and six it got wrong. Its guess is above each photo:

![Twelve ship photos with layer 0’s guess above each. The six in the top row were called ship. The six in the second row were called truck, truck, airplane, dog, airplane and dog.](ships-at-layer-0.webp)

I wanted to see if the predictions were based on blue. So I counted the blue pixels of each ship photo. A pixel counts as blue if its blue number is higher than its red and green. Then it showed that the ships layer 0 classified correctly were 67% blue on average whereas the missed ones were 44% blue on average.

But this doesn't tell us whether layer 0 recognizes ships or just reacts to blue. To separate the two, I needed photos that are very blue but have no ship in them. If layer 0 says "ship" for those too, it's probably reacting to the color.

So I sorted all 5,000 photos by how blue they are and took the bluest tenth, about 500. Then I removed every real ship, and every real airplane from the bluest pictures I picked, because airplanes are often photographed against a blue sky. That left 173 photos.

None of them shows a ship or an airplane, but layer 0 called 137 of them one or the other. That's 79 out of 100. I did the same with the other nine tenths of the photos, the less blue ones, and there it was only 13 out of 100.

So layer 0 leans heavily on blue. It isn't the whole story, though. The red ship in the second row is about two-thirds blue, and layer 0 still called it a truck.

## What the first four blocks add

By layer 4, the probe gets 70 out of 100 photos right. Now let's look at the 30 it gets wrong.

![Two tables of real class against guess, out of 100, for layers 4 and 12. Orange boxes mark vehicles and animals. At layer 4 most mistakes stay inside a box, such as 20 cats called dog. At layer 12 the correct guesses are 89 to 97 and few mistakes remain.](confusion.webp)

Each row is a real class, and each column is a guess. If we take the cat row at layer 4, then we can see that out of 100 cats, 56 were classified as cat and 20 were classified as dog, and 7 were classified as bird.

Now if we look at the orange boxes, one holds the vehicles and the other holds the animals, and almost everything falls inside them. When layer 4 is wrong, it usually mistakes an animal for another animal, or a vehicle for another vehicle. If we ask only “animal or vehicle?”, it would be right 94 times out of 100. Layer 0 would be right 75 times, and always saying “animal” would get about 60.

## What is left for the other eight

By layer 4, the model can usually distinguish an animal from a vehicle. What’s left is mostly telling similar classes apart, and some classes are harder than others. The easiest way to see is to follow two of them, frogs and cats:

![Accuracy by layer for each class. Frog reaches 81% by layer 4. Cat is at 7% at layer 0, 56% at layer 4 and 89% at layer 12. The other eight classes are in gray.](frogs-and-cats.webp)

It can be seen from the graph that at layer 4, the probe gets 81 out of 100 frogs right, but in case of cats it's only 56 out of 100. Then it climbs slowly and it passes 80 finally at layer 11.

Some might question why it is hard to classify cats? My guess is because they mostly look like dogs. Both have fur, four legs and two ears which in a photo this small is hard to differentiate correctly. Even at layer 12, the probe misclassifies 7 out of 100 cats as dogs and 10 dogs as cats.

Surprisingly it seems like normal human beings find cats hard to distinguish too. There is one study where people were used to classify the CIFAR-10 dataset like [this one](https://arxiv.org/abs/1811.07270). The result looked similar to our experiment. They correctly classified 94 out of 100 overall but 85 out of 100 when it came to cats which is the lowest. Andrej Karpathy [tried it too](https://karpathy.github.io/2011/04/27/manually-classifying-cifar10/) with 400 photos and got about 94%. He also made the comment about cats and dogs coming in so many poses so it's hard to distinguish.

At layer 0, there's little more than color. By layer 4, the model can usually tell what kind of thing is in the photo, an animal or a vehicle. The other eight blocks mostly work out which one it is, like a cat or a dog.

Other researchers have seen a similar order. [One study](https://arxiv.org/abs/2503.24071) of Vision Transformers found colors and textures in the early layers and objects and animals in the later ones.

## What this study can't tell you

A probe shows what can be read from a layer. It doesn't show that the model uses it.

[One study](https://arxiv.org/abs/2510.09794) shows the difference. Researchers trained a Vision Transformer to count the shapes in a picture. Then they put probes on its layers, as I did. In the middle layers, the probe could tell how many shapes there were from the CLS token, and it was right more than 90% of the time. So the count was already there.

But was the model using it? To find out, they took two pictures, one with one shape and one with two. While the model was working on the first picture, they stopped at a middle layer, removed its CLS token, and put in the CLS token from the second picture. Then they let the model finish.

If the model relied on the count in that token, it should now answer "two". It still answered "one". Only when they made the swap in the last layers did the answer change.

So a probe can find something in a layer that the model isn't relying on there. The same goes for my results. I can say that layer 4 holds enough to tell a cat from a truck. I can't say that the model uses it.

My test was also a friendly one. The model had already learned from millions of labeled pictures, and cats, dogs and ships were among them. With stranger photos, the later layers don't always win. When [researchers covered the same kind of photos in random specks](https://arxiv.org/abs/2603.05280), a layer in the middle did better than the last one.

And this is one model, tested on ten classes of tiny photos. "The first four blocks did most of the work" is true for this test. A harder one, like telling apart a hundred kinds of birds, might need the later blocks much more.

## Back to the boat

We started with a question: what is the model working out so early, and what is left for the other eight blocks?

The boat on land shows it well. At first, the model had little more than color to go on, and the probe said truck. In the next two layers it said horse, which isn't even close. From layer 3 it said truck again. That's still wrong, but a truck and a boat are both vehicles. Only in the last two layers did it say ship.

That's one photo, but the 5,000 test photos showed the same order overall:

- **At the start:** mostly color.
- **By layer 4:** what kind of thing it is, an animal or a vehicle.
- **By layer 12:** which one it is, a cat or a dog, a truck or a ship.

So the model doesn't recognize a boat in one step. It gets the rough idea early, and spends the rest of its layers on the details.

## Read next

- [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929): the paper that introduced the Vision Transformer.
- [Understanding intermediate layers using linear classifier probes](https://arxiv.org/abs/1610.01644): the paper behind the probes used here.

~ I used LLMs to draw some of the figures and draft parts of this article. I checked everything myself, and any mistakes are mine.
