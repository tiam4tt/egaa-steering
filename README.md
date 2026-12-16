# Energy-Gated Activation Addition (EGAA)

## What EGAA is

EGAA is a method. It changes how a language model writes. It does not retrain the model.

A language model is a computer program. It reads text and writes an answer. It learns from large amounts of text before you use it.

The model has internal settings. These settings steer what it writes. EGAA changes a few of these settings. The model itself stays the same.

The name has three parts:

- Energy means how strongly an internal setting reacts.
- Gated means only strong changes pass a test.
- Activation addition means adding a small change to the model's internal state.

## What EGAA can do

- It can follow a behavior or a style. You show it with two groups of example requests. One group shows the behavior you want. The other group shows the behavior you do not want.
- At strength zero, EGAA changes nothing. The model writes as it did before.
- It keeps normal language quality. It does not break the way the model writes.
- Each request in a group can use its own strength.
- It can store the change inside the model. Then it needs no extra work while the model writes.
- It uses no fixed rules. It uses no text filters. It uses no hard-coded answers.

## How EGAA works

EGAA works in three steps.

1. Find the always-on settings. EGAA reads normal sample text. It marks the settings that are active almost all the time. These settings help the model write fluent text. You can remove them from the change. This keeps the writing natural.

2. Find the direction. You give two groups of requests. One group shows the wanted behavior. The other group shows the unwanted behavior. EGAA compares the internal activity of both groups. It keeps the biggest differences. This set of differences is the direction. There are two ways to choose it. Static choice keeps an exact share of the settings. A share is a fixed part of all the settings. Dynamic choice first drops weak differences. It uses a strength test against the model's normal activity level. The normal activity level is how much the model usually reacts. Then dynamic choice keeps no more than the allowed share. If no difference passes the test, it keeps none.

3. Apply the direction. EGAA uses one strength control. Zero changes nothing. A positive strength moves the model toward the first group. A negative strength moves it away. You can apply the change while the model writes. Or you can store it inside one part of the model.

## What is in this project

This project holds only two things. The folder `egaa/` holds the core code. This file, `README.md`, explains the method.

The project has no built-in requests. It has no sample text. It has no model files. It has no fixed file paths. It has no saved setups. The caller gives every input. The caller also chooses where every output goes.

## What you need

- Python 3.13 or newer. Python is a free programming language.
- PyTorch, Transformers, and Accelerate. These are free Python tools. They run language models.
- A model on your computer. Or the name of a model to download. A model is the program that reads and writes text.

## Short notes

- EGAA writes text in groups. One request must give the same result as that request inside a larger group.
- The two ways to choose the direction and the strength are inputs. The caller sets them.
- A saved setup file stores the settings that were found and the direction. It also has a short description file that people can read.
- The project uses the MIT License.
