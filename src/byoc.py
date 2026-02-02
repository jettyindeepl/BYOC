from databricks_langchain import ChatDatabricks
import json
import os
import re
from jinja2 import Environment, FileSystemLoader, select_autoescape


class BYOC:
    """Build Your Own Classifier - An interactive classification system with iterative refinement."""
    
    def __init__(self, llm_endpoint, dataset_dir, max_questions_per_sample=1):
        """Initialize the BYOC classifier.
        
        Args:
            llm_endpoint: The Databricks LLM endpoint to use
            dataset_dir: Path to the dataset directory
            max_questions_per_sample: Maximum number of questions to ask per training sample (M parameter)
        """
        self.llm_endpoint = llm_endpoint
        self.max_questions_per_sample = max_questions_per_sample
        
        # Set up paths
        base_dir = os.path.dirname(__file__)
        self.dataset_dir = dataset_dir
        prompts_path = os.path.join(base_dir, '..', 'prompts')
        
        # Initialize Jinja2 environment
        self.jinja_env = Environment(
            loader=FileSystemLoader(prompts_path),
            autoescape=select_autoescape(['html', 'xml']),
            trim_blocks=True,
            lstrip_blocks=True
        )
        
        # Initialize state
        self.class_descriptions = None
        self.class_names = None
        self.purpose = None
        self.training_samples = None
    
    def get_response(self, system_instruction, user_instruction):
        """Get response from LLM for a given system instruction & user instruction."""
        try:
            # Create ChatDatabricks instance
            chat_model = ChatDatabricks(endpoint=self.llm_endpoint)
            
            # Create messages
            messages = [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_instruction}
            ]
            
            # Get response from Databricks
            response = chat_model.invoke(messages)
            return response.content
        except Exception as e:
            # handle errors like finish_reason, refusal, content_filter, etc.
            return str(e)
    
    def render_template(self, template_name, **context):
        """Render a Jinja2 template with the given context.
        
        Args:
            template_name: Name of the template file (e.g., 'question_generation.j2')
            **context: Variables to pass to the template
        
        Returns:
            tuple: (system_instructions, user_instructions)
        """
        template = self.jinja_env.get_template(template_name)
        
        # Render the full template
        rendered = template.render(**context)
        
        # Extract system and user blocks
        # The blocks are rendered inline, so we need to split them
        system_match = re.search(r'{% block system %}(.+?){% endblock %}', template.source(), re.DOTALL)
        user_match = re.search(r'{% block user %}(.+?){% endblock %}', template.source(), re.DOTALL)
        
        # Create separate templates for system and user
        system_template = self.jinja_env.from_string(system_match.group(1) if system_match else '')
        user_template = self.jinja_env.from_string(user_match.group(1) if user_match else '')
        
        system_instructions = system_template.render(**context).strip()
        user_instructions = user_template.render(**context).strip()
        
        return system_instructions, user_instructions
    
    def load_training_data(self, filename):
        """Load training samples data from json file."""
        training_data_path = os.path.join(self.dataset_dir, 'training_samples', filename)
        with open(training_data_path, 'r') as file:
            training_data = json.load(file)
        return training_data["purpose"], training_data["examples"]
    
    def load_initial_class_description(self):
        """Load initial class description."""
        initial_class_description_path = os.path.join(self.dataset_dir, 'class_descriptions', 'initial.json')
        with open(initial_class_description_path, 'r') as file:
            initial_class_description = json.load(file)
        return initial_class_description["classes"]
    
    def write_final_class_description(self, class_description, filename='final.json'):
        """Write final class description.
        
        Args:
            class_description: The class descriptions dictionary to write
            filename: Name of the output file (defaults to 'final.json')
        """
        final_class_description_path = os.path.join(self.dataset_dir, 'class_descriptions', filename)
        with open(final_class_description_path, 'w') as json_file:
            json.dump(class_description, json_file, indent=4)
    
    def gen_question(self, x, dC, Qit, nC, p):
        """Generate a question for classification.
        
        Args:
            x: Text to be classified
            dC: Class description in the previous iteration
            Qit: Set of question-answer from the previous iteration
            nC: Names of classes
            p: Purpose of classification
        """
        system_instructions, user_instructions = self.render_template(
            'question_generation.j2',
            class_list=nC,
            classification_task_description=p,
            class_description_dictionary=dC,
            texttobeclassified=x,
            question_answer_dict=Qit if Qit else None
        )
        
        return self.get_response(system_instructions, user_instructions)
    
    def ask_user(self, question):
        """Ask user a question and get their answer."""
        print(question)
        answer = input("Answer: ")
        return answer
    
    def interactive_predict(self, t, p, nC, dC, Q):
        """Make an interactive prediction.
        
        Args:
            t: Text to be classified
            p: Text description of the purpose of classifier
            nC: Names of classes
            dC: Classes description
            Q: Question-answer set
        """
        system_instructions, user_instructions = self.render_template(
            'interactive_annotation.j2',
            class_list=nC,
            classification_task_description=p,
            class_description_dictionary=dC,
            texttobeclassified=t,
            question_answer_dict=Q if Q else None
        )
        
        return self.get_response(system_instructions, user_instructions)
    
    def update(self, class_desc, t, Q, ycap, y, e, p, nC, dC):
        """Update class descriptions based on user feedback.
        
        Args:
            class_desc: User provided class description
            t: Text to be classified
            Q: Question-Answer set for the corresponding classification task
            ycap: Model predicted label for the text
            y: Ground truth label provided by the user
            e: User provided explanation of why the t belongs to y
            p: Purpose of the classification task
            nC: Names of classes
            dC: Classes description
        """
        system_instructions, user_instructions = self.render_template(
            'refining_class_description.j2',
            class_list=nC,
            classification_task_description=p,
            class_description_dictionary=dC,
            texttobeclassified=t,
            question_answer_dict=Q if Q else None,
            model_prediction=ycap,
            correct_class=y,
            class_to_be_updated=y,
            user_explanation=e
        )
        
        return self.get_response(system_instructions, user_instructions)
    
    def train(self, p, nC, D):
        """Train the classifier with interactive refinement.
        
        Args:
            p: Text description of the purpose of classifier
            nC: Names of classes
            D: Training samples in <Text:<label:description>> format
        
        Returns:
            Updated class descriptions dictionary
        """
        # Load initial class description (as per paper: dC,0)
        dC = self.load_initial_class_description()
        
        # Initial an empty set of question & answers
        qa_set = {}
        for key in D.keys():
            for i in range(1, self.max_questions_per_sample + 1):
                # Generate a question and add it to the qa set
                try:
                    response = self.gen_question(key, dC, qa_set, nC, p)
                    
                    # Ask the user to answer the question
                    answer = self.ask_user(response)
                    
                    # From response extract only the question
                    match = re.search(r'Question:(.*)Explanation:', response, re.DOTALL)
                    question = match.group(1)
                    
                    # Add question-answer set into qa set
                    qa_set[question] = answer
                    
                except Exception as e:
                    print("Exception while calling the llm api", e)
                    return
            
            prediction = self.interactive_predict(key, p, nC, dC, qa_set)
            
            # From prediction, extract class & reflection
            match = re.search(r'Class:(.*)Reflection(.*):', prediction, re.DOTALL)
            ycap = match.group(1)
            ecap = match.group(2)
            
            label = D[key]["name"]
            e = D[key]["description"]
            
            # Update the description of the class
            response = self.update(dC[label], key, qa_set, ycap, label, e, p, nC, dC)
            
            # From response extract only the question
            match = re.search(r'Description:(.*)Reason:', response, re.DOTALL)
            dC[label] = match.group(1)
        
        return dC
