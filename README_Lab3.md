# ConvolutionalNeuralNetworks

Practical Lab 3 on Dogs vs Cats image classification: a custom CNN trained from scratch compared with VGG16 pre-trained on ImageNet and fine-tuned, with exploratory data analysis, callbacks, model comparison and error analysis.

## Practical Lab 3: Vanilla CNN and Fine-Tuned VGG16 for Dogs vs Cats Classification

This lab follows a common practice of deep learning engineers: take an existing model that already does something similar, and fine-tune it for the task at hand. It uses a 5,000-image subset of the Kaggle Dogs vs Cats dataset to classify each photo as a cat or a dog. A custom convolutional network trained from scratch is compared with VGG16, which was pre-trained on ImageNet and adapted to this task.

## What the Lab Does

1. **Obtain the data.** Use 5,000 images from the original Kaggle training set, split into train (2,000), validation (1,000) and test (2,000), with equal numbers of cats and dogs in each split. Check the counts and skip hidden macOS metadata files.
2. **Explore the data.** Review class balance, sample images, image dimensions, aspect ratios, file sizes, formats, colour modes and mean brightness by class. Check for corrupt files and for exact duplicates across splits. All 5,000 files are valid RGB JPEGs, with no corrupt files and no duplicates. Images range from 59×41 to 1050×768 px and are mostly 4:3 landscape, so all are resized to 180×180.
3. **Build the data pipeline.** Load the splits with `image_dataset_from_directory`, shuffling the training set only. Apply random flip, rotation and zoom augmentation inside each model, so it runs during training only. Train both models with the same callbacks: a `ModelCheckpoint` that saves the best model by validation loss, early stopping, learning-rate reduction and a training log.
4. **Train a custom CNN.** Use four Conv–BatchNorm–ReLU–MaxPool blocks (32 to 256 filters), global average pooling, dropout of 0.5 and a sigmoid output (390 K parameters). Plot the training and validation accuracy and loss curves. The best checkpoint (epoch 44) shows mild underfitting rather than overfitting: training accuracy is 77.7 % and validation accuracy 74.3 %.
5. **Fine-tune VGG16.** Load VGG16 pre-trained on ImageNet without its top layers, and add a new head (Flatten, Dense 256, Dropout, sigmoid). First train the head with the convolutional base frozen. Then unfreeze block 5 and fine-tune it at a learning rate of 1e-5. Plot both stages and choose between the two checkpoints on validation loss only. Fine-tuning overfitted (validation loss 0.0936 vs 0.0821), so the frozen-base checkpoint was selected.
6. **Evaluate the best models on the test set.** Reload the best saved version of each model, then report accuracy, confusion matrices, precision, recall, F1-score and precision-recall curves. VGG16 reaches 98.1 % test accuracy against 75.0 % for the custom CNN: 39 mistakes against 501 out of 2,000 images, with an average precision of 0.999 against 0.839. McNemar's test confirms the difference is significant (p ≈ 1.4 × 10⁻¹¹⁸).
7. **Review errors and limitations.** Inspect the most confident mistakes of each model, the images both models got wrong, and errors by image size. The custom CNN relies on background cues: cats on grass are predicted as dogs, and dogs in cages as cats. VGG16 mostly mistakes small, fluffy dogs for cats, and is fully confident even when wrong. The dataset also contains some label noise. The sample is small, training ran on a CPU only, and a single data split was used.
8. **Draw conclusions.** Summarise the findings, the trade-offs between accuracy, model size (VGG16 is 46× larger) and training time (117 vs 35 minutes), and the limitations. Propose improvements: longer and gentler fine-tuning, more capacity for the custom CNN, modern backbones such as EfficientNet, probability calibration, and label cleaning.

## Files

- `Lab3.ipynb` contains the code, plots, metrics, model comparisons, talking points and discussion.
- `requirements.txt` lists the Python dependencies.
- `README_Lab3.md` summarizes the workflow and findings.
