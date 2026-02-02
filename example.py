"""Example usage of the BYOC library."""

import os
from src import BYOC


def main():
    """Example of how to use the BYOC classifier."""
    # Set your LLM endpoint
    llm_endpoint = "your_llm_endpoint_here"  # TODO: Set your LLM endpoint
    
    # Set the dataset directory
    dataset_dir = os.path.join(os.path.dirname(__file__), 'dataset')
    
    # Initialize BYOC classifier
    classifier = BYOC(
        llm_endpoint=llm_endpoint,
        dataset_dir=dataset_dir,
        max_questions_per_sample=1
    )
    
    # Load initial class descriptions
    initial_class_descriptions = classifier.load_initial_class_description()
    
    # Extract class names
    class_names = list(initial_class_descriptions.keys())
    
    # Load training data
    purpose, training_samples = classifier.load_training_data("survey_question_classifier_samples.json")
    
    # Train the classifier with interactive refinement
    refined_class_descriptions = classifier.train(purpose, class_names, training_samples)
    
    # Save the refined class descriptions
    classifier.write_final_class_description(refined_class_descriptions)
    
    print("Training complete! Final class descriptions saved.")


if __name__ == "__main__":
    main()
