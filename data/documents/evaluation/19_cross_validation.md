# Cross Validation

## Introduction

Cross-validation is a model evaluation technique that estimates how well a model may generalize to unseen observations.

## Core Concepts

In K-fold cross-validation, data is divided into K folds. The model is trained K times, each time using a different fold for validation and the remaining folds for training.

## Practical Example

A data scientist can use five-fold cross-validation to compare different classification algorithms.

## Advantages

Makes efficient use of available data and provides a more robust performance estimate than a single split.

## Limitations

Requires repeated model training and can be computationally expensive.

## Important Terminology

K-fold, validation fold, training fold, stratification, data leakage

