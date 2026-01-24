
# Sentiment Analysis on IMDB Reviews with LSTM

A deep learning project that classifies IMDB movie reviews as positive or negative using Long Short-Term Memory (LSTM) neural networks.

## Project Overview

This project builds and trains an LSTM-based neural network to perform binary sentiment classification on a dataset of 50,000 IMDB movie reviews. The model achieves high accuracy in predicting whether a review expresses a positive or negative sentiment.

## Dataset

- **Source:** [IMDB Dataset of 50k Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- **Size:** 50,000 reviews
- **Train/Test Split:** 80/20
- **Classes:** Positive and Negative sentiments

## Model Architecture

The LSTM model consists of three main layers:

1. **Embedding Layer**
   - Input dimension: 5,000 (vocabulary size)
   - Output dimension: 128
   - Input length: 200 (padded sequence length)

2. **LSTM Layer**
   - Units: 128
   - Dropout: 0.2
   - Recurrent Dropout: 0.2

3. **Dense Output Layer**
   - Units: 1
   - Activation: Sigmoid (binary classification)

## Requirements

- Python 3.7+
- TensorFlow 2.x
- Keras
- Pandas
- Scikit-learn
- Kaggle API

## Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd <your-repo-directory>
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up Kaggle API credentials:**
   - Download your `kaggle.json` file from [Kaggle Account Settings](https://www.kaggle.com/account)
   - Place it in the project directory or in `~/.kaggle/` directory

## Usage

Run the notebook to train and test the model:

```bash
jupyter notebook "Sentiment Analysis on IMDB Reviews with LSTM  Deep Learning Projects.ipynb"
```

### Making Predictions

The project includes a `predict_sentiment()` function that classifies new reviews:

```python
review = "This movie was fantastic. I loved it."
sentiment = predict_sentiment(review)
print(f"The sentiment of the review is: {sentiment}")
```

## Model Training

- **Optimizer:** Adam
- **Loss Function:** Binary Crossentropy
- **Metrics:** Accuracy
- **Epochs:** 5
- **Batch Size:** 64
- **Validation Split:** 20%

## Results

The trained model achieves high accuracy on the test set for binary sentiment classification. Evaluation metrics include:
- Test Loss
- Test Accuracy

Run the evaluation cell in the notebook to see detailed results.

## Project Workflow

1. **Data Collection:** Downloads IMDB dataset using Kaggle API
2. **Data Preprocessing:** Tokenizes text and applies padding
3. **Model Building:** Constructs LSTM architecture
4. **Model Training:** Trains on 40,000 reviews with validation
5. **Model Evaluation:** Tests on 10,000 reviews
6. **Prediction:** Makes predictions on new reviews

## Example Predictions

```
"This movie was fantastic. I loved it." → Positive
"This movie was not that good" → Negative
"This movie was ok but not that good." → Negative
```

## Key Technologies

- **TensorFlow/Keras:** Deep learning framework
- **LSTM:** Recurrent neural network for sequence processing
- **Tokenizer:** Text preprocessing
- **Pad Sequences:** Standardizing input length

## Future Enhancements

- Experiment with different LSTM architectures (bidirectional, stacked)
- Implement attention mechanisms
- Fine-tune hyperparameters for better accuracy
- Deploy as a REST API
- Add data augmentation techniques
- Visualize training history and model performance

## Notes

- Text reviews are tokenized into sequences with a maximum vocabulary of 5,000 words
- All sequences are padded to a fixed length of 200 tokens
- The model uses dropout to prevent overfitting

## License

This project is open source and available under the MIT License.

## Author

Created as a deep learning project for sentiment analysis.

## Acknowledgments

- IMDB for the dataset
- TensorFlow/Keras community for the deep learning framework
- Kaggle for providing easy dataset access
