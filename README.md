# BYOC - Build Your Own Classifier

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Version](https://img.shields.io/badge/version-2.0.0-green.svg)](https://github.com/jettyindeepl/BYOC)

An interactive classification system with iterative refinement using Large Language Models (LLMs). BYOC enables you to build custom text classifiers through an interactive question-answering process that refines class descriptions based on user feedback.

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Dataset Structure](#dataset-structure)
- [License](#license)

## Installation

### From Source

```bash
git clone https://github.com/jettyindeepl/BYOC.git
cd BYOC
pip install -e .
```

### Using pip (once published)

```bash
pip install byoc
```

## Quick Start

```python
from src import BYOC
import os

# Initialize the classifier
classifier = BYOC(
    llm_endpoint="your_databricks_endpoint",
    dataset_dir="path/to/your/dataset",
    max_questions_per_sample=1
)

# Load initial class descriptions
initial_descriptions = classifier.load_initial_class_description()
class_names = list(initial_descriptions.keys())

# Load training data
purpose, training_samples = classifier.load_training_data("your_samples.json")

# Train with interactive refinement
refined_descriptions = classifier.train(purpose, class_names, training_samples)

# Save refined descriptions
classifier.write_final_class_description(refined_descriptions)
```

## Usage

### Step 1: Prepare Your Dataset

Create a dataset directory with the following structure:

```
dataset/
├── class_descriptions/
│   └── initial.json          # Initial class descriptions
└── training_samples/
    └── your_samples.json      # Training samples
```

### Step 2: Initialize BYOC

```python
from src import BYOC

classifier = BYOC(
    llm_endpoint="databricks://your-endpoint",
    dataset_dir="./dataset",
    max_questions_per_sample=2  # Number of questions per training sample
)
```

### Step 3: Run Interactive Training

The classifier will:

1. Generate questions about your training samples
2. Ask you to answer them
3. Make predictions based on your answers
4. Refine class descriptions based on corrections

```python
# The train() method handles the entire interactive process
refined_descriptions = classifier.train(
    purpose="Classification task description",
    class_names=["Class1", "Class2", "Class3"],
    training_samples=samples_dict
)
```

## Dataset Structure

### Initial Class Descriptions (`initial.json`)

```json
{
  "classes": {
    "Class1": "Initial description of Class1",
    "Class2": "Initial description of Class2",
    "Class3": "Initial description of Class3"
  }
}
```

### Training Samples (`your_samples.json`)

```json
{
  "purpose": "Describe the purpose of your classification task",
  "examples": {
    "Sample text 1": {
      "name": "Class1",
      "description": "Why this text belongs to Class1"
    },
    "Sample text 2": {
      "name": "Class2",
      "description": "Why this text belongs to Class2"
    }
  }
}
```

## Development

### Requirements

- Python >= 3.8
- databricks-langchain
- jinja2

See [requirements.txt](requirements.txt) for complete dependencies.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
