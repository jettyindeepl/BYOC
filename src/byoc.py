import openai
import json
import os
import re


#Get response from LLM for a given system instruction & user instruction
def get_response(system_instruction, user_instruction):
    try:
        # create a chat completion using the openAI API
        response = openai.chat.completions.create(
            model = "gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_instruction}
            ])
        return response.choices[0].message.content
    except Exception as e:
        # handle errors like finish_reason, refusal, content_filter, etc.
        return e    

#load the question_generation json file
question_generation = os.path.join('..', 'prompts','question_generation.json')
def load_question_generation():
    with open(question_generation, 'r') as file:
        question_generation_prompts = json.load(file)
    return question_generation_prompts

#load interactive annotation json file
interactive_annotation = os.path.join('..', 'prompts','interactive_annotation.json')
def load_interactive_annotation():
    with open(interactive_annotation, 'r') as file:
        interactive_annotation_prompts = json.load(file)
    return interactive_annotation_prompts

#load refining class description json file
refining_class_description = os.path.join('..', 'prompts','refining_class_description.json')
def load_refining_class_description():
    with open(refining_class_description, 'r') as file:
        refining_class_description_prompts = json.load(file)
    return refining_class_description_prompts

#load training samples data from json file
def load_training_data(filename):
    training_data_path = os.path.join('..','dataset','training_samples',filename)
    with open(training_data_path, 'r') as file:
        training_data = json.load(file)
    return training_data["purpose"], training_data["examples"]    

#load initial class decription
initial_class_description_path = os.path.join('..', 'dataset','class_descriptions', 'initial.json')
def load_initial_class_description():
    with open(initial_class_description_path, 'r') as file:
        initial_class_description = json.load(file)
    return initial_class_description["classes"]

#write final class description
final_class_description_path = os.path.join('..', 'dataset','class_descriptions', 'final.json')
def write_fina_class_description(class_description):
    with open(final_class_description_path, 'w') as json_file:
        json.dump(class_description, json_file, indent=4)

def GenQuestion(x, dC, Qit,nC,p):
    """x: is the text to be classified
       dC: is the class description in the previous iteration
       Qit: is the set of question-answer from the previous iteration"""
    question_generation_prompts = load_question_generation()
    system_instructions = question_generation_prompts["system_instructions"]
    user_instructions = question_generation_prompts["user_instructions"]

    #update class list in user instructions
    user_instructions = user_instructions.replace('<class_list>',str(nC))

    #update task description, which is purpose
    user_instructions = user_instructions.replace('<classification_task_description>',p)

    #update class description dictionary in user instructions
    user_instructions = user_instructions.replace('<class_description_dictionary>',str(dC))

    #update text to be classified in user instructions
    user_instructions = user_instructions.replace('<texttobeclassified>',str(x))

    #update q&a in user instructions
    user_instructions = user_instructions.replace('<question_answer_dict>',str(Qit))

    return(get_response(system_instructions, user_instructions))


def user(question):
    print(question)
    answer = input("Answer: ")    
    return answer

def interactive_predict(t,p, nC, dC,Q):
    """ t = text to be classidied
        p = text description of the purpose of classifier
        nC= names of classes
        dC = classes description
        Q = question-answer set"""
    interactive_annotation_prompts = load_interactive_annotation()
    system_instructions = interactive_annotation_prompts["system_instructions"]
    user_instructions = interactive_annotation_prompts["user_instructions"]

    #update class list in user instructions
    user_instructions = user_instructions.replace('<class_list>',str(nC))

    #update task description, which is purpose
    user_instructions = user_instructions.replace('<classification_task_description>',p)

    #update class description dictionary in user instructions
    user_instructions = user_instructions.replace('<class_description_dictionary>',str(dC))

    #update text to be classified in user instructions
    user_instructions = user_instructions.replace('<texttobeclassified>',str(t))

    #update q&a in user instructions
    user_instructions = user_instructions.replace('<question_answer_dict>',str(Q))

    return(get_response(system_instructions, user_instructions))

def Update(class_desc,t,Q,ycap,y,e,p,nC,dC):
    """class_desc: User provided class description
       t : text to be classified
       Q : Question-Answer set for the corresponding classification task
       ycap: Model predicted lable for the text
       y : Ground truth lable provided by the user
       e : user provided explanation of why the t belongs too y
       p : purpose of the classification task
       nC= names of classes
       dC = classes description       
       """
    
    refining_class_description_prompts = load_refining_class_description()
    system_instructions = refining_class_description_prompts["system_instructions"]
    user_instructions = refining_class_description_prompts["user_instructions"]

    #update class list in user instructions
    user_instructions = user_instructions.replace('<class_list>',str(nC))

    #update task description, which is purpose
    user_instructions = user_instructions.replace('<classification_task_description>',p)

    #update class description dictionary in user instructions
    user_instructions = user_instructions.replace('<class_description_dictionary>',str(dC))

    #update text to be classified in user instructions
    user_instructions = user_instructions.replace('<texttobeclassified>',str(t))

    #update q&a in user instructions
    user_instructions = user_instructions.replace('<question_answer_dict>',str(Q))

    #update model prediction in user instruction
    user_instructions = user_instructions.replace('<model_prediction>',str(ycap))

    #update class to be predicted in user instruction
    user_instructions = user_instructions.replace('<class_to_be_updated>',str(y))

    #update user explanation in user instruction
    user_instructions = user_instructions.replace('<user_explanation>',str(e))

    return(get_response(system_instructions, user_instructions))           

def byoc(p,nC,D):
    """ p = text description of the purpose of classifier
        nC = names of classes
        D = Training samples in <Text:<lable:description>> format """
    
    #load initial class description (as per paper: dC,0)
    dC = load_initial_class_description()

    #initial an empty set of question & answers
    qa_set = {}
    for key in D.keys():
        for i in range(1,2): #change to hyper parameter M
            #generate a question and add it to the qa set
            try:
                response = GenQuestion(key,dC,qa_set,nC,p)

                #ask the user to answer the question
                answer = user(response)

                #from response extract only the question
                match = re.search(r'Question:(.*)Explanation:', response, re.DOTALL)
                question = match.group(1)

                #add question-answer set into qa set
                qa_set[question] = answer
                             
            except Exception as e:
                print("Exception while calling the llm api", e)
                return
        prediction = interactive_predict(key,p,nC,dC,qa_set)

        #from prediction, extract class & reflection
        match = re.search(r'Class:(.*)Reflection(.*):', prediction, re.DOTALL)
        ycap = match.group(1)        
        ecap = match.group(2)    

        lable = D[key]["name"]
        e = D[key]["description"]

        #update the description of the class
        response = Update(dC[lable], key, qa_set ,ycap, lable, e,p,nC,dC)

        #from response extract only the question
        match = re.search(r'Description:(.*)Reason:', response, re.DOTALL)
        dC[lable] = match.group(1)
    return dC



def main():
    #load intial class descriptions (as per paper dC,0) into a local variable, the output is a class:description dict
    dC = load_initial_class_description()


    #extract the class names from the above dict, convert it into a list and store it in a local variable
    nC = []
    keys = dC.keys()
    for key in keys:    
        nC.append(key)

    #load training data and get purpose and training samples
    p,D = load_training_data("survey_question_classifier_samples.json")

    #fine tune class description
    dC = byoc(p,nC,D)

    # Open a file in write mode and dump the dictionary into the JSON file
    write_fina_class_description(dC)

if __name__ == "__main__":
    main()