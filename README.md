# 🍛 currywurst-or-curry

> Can a neural network tell German food from Indian food? Yes. Surprisingly well.

A beginner-friendly image classifier built with FastAI and ResNet18 that distinguishes between Indian and German cuisine. Images are scraped from the web, a pretrained model is fine-tuned in minutes, and the result can identify food from a photo with ~90%+ confidence.

---

## How it works

1. **Scrape** ~100 images each of Indian and German food using DuckDuckGo image search
2. **Clean** the dataset by removing corrupt or unreadable images
3. **Train** a ResNet18 model using transfer learning via FastAI's `fine_tune`
4. **Predict** the cuisine of any food photo

---

## Quickstart

Run on Kaggle (recommended — free GPU, no setup):

1. Upload `which-food-in-de.ipynb` to [kaggle.com/code](https://www.kaggle.com/code)
2. Enable internet: top right `>|` → set **Internet** to on (requires phone verification)
3. Run all cells

---

## Requirements

```bash
pip install ddgs fastai
```

---

## Project structure

```
food/
├── indian food/      # ~100 scraped images
└── german food/      # ~100 scraped images
which-food-in-de.ipynb
indian-food.jpg       # test image
german-food.jpg       # test image
```

---

## Example output

```
this is indian food
probability: 0.7470

this is german food
probability: 0.9398
```

---

## Key concepts

**Transfer Learning** — ResNet18 comes pretrained on 1.2M ImageNet images. It already understands edges, textures, and shapes. `fine_tune` adapts that knowledge to your specific task in just a few minutes instead of training from scratch.

**`fine_tune` vs `fit`** — `fine_tune` first trains only the last layer (frozen pretrained layers), then unfreezes everything and trains all layers together at a low learning rate. This preserves pretrained knowledge while adapting to your data.

**`parent_label`** — FastAI infers the class of each image from its parent folder name. So `food/german food/img1.jpg` gets labeled `german food` automatically.

---

## Built with

- [FastAI](https://docs.fast.ai/)
- [ResNet18](https://arxiv.org/abs/1512.03385)
- [DuckDuckGo Search](https://github.com/deedy5/ddgs)
- Kaggle (training environment)
