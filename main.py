from Stacking_agent.Stacking import *
import os
import argparse
from tqdm import tqdm
from Stacking_agent.tools import *
from Stacking_agent.utils import *
from Stacking_agent.generator import *
import json
from datetime import datetime
from sklearn.metrics import f1_score
from sklearn.metrics import roc_curve, auc
import time

def main():
    parser = argparse.ArgumentParser(description="The Stacking framework")
    parser.add_argument('--Task', type=str, help="The chemical task for Agent", required=True)
    parser.add_argument('--tools', type=str, help="The tools for Agent", required=False)
    parser.add_argument('--topN', type=int, help="The top N of the tools for stacking", required=True)
    parser.add_argument('--tool_number', type=int, help="The number of tools for one Agent", required=True)
    parser.add_argument('--train_data_number', type=int, help="The number of training data", required=True)
    parser.add_argument('--no_train',action='store_true', help="You can choose the test agent")
    parser.add_argument('--Stacking',type=str,help="When you choose no_train, please fill in the structure you want to run", required=False)

    args = parser.parse_args()
    test_agent = args.Stacking
    task = args.Task
    tools = args.tools
    topN = args.topN
    tool_number = args.tool_number
    train_data_number = args.train_data_number
    no_train = args.no_train
    print(tools)
    debug = True
    score =0
    print(task)
    try:
        task_name = task.split('_')[1]
        print(task_name)
        UniMol.set_task(task_name)
    except:
        pass
    # Safely parse tools only when provided
    if tools is not None:
        try:
            tool_names = eval(tools)  # Get list of tool names as strings
            # Convert tool names to tool instances
            tools = []
            for tool_name in tool_names:
                # Import the tool class from globals and instantiate it
                if tool_name in globals():
                    tool_instance = globals()[tool_name]()
                    tools.append(tool_instance)
                else:
                    raise ValueError(f"Tool '{tool_name}' not found in available tools")
        except Exception as e:
            raise ValueError(f"Invalid --tools format. Error: {str(e)}")

    task_query,task_description = task2query(task)
    Agent_tool.set_description(task_description)
    Agent_tool.set_task_name(task)
    Agent_tool.set_task_query(task_query)
    generator = ToolGenerator()
    if no_train:
        final_agent,wo = generator.generate(test_agent)

    ## Task
    if task == 'Molecule_Design':
        if not no_train:
            with open('./Dataset/Molecule_Design/train.json','r',encoding='utf-8')    as f:
                train_data = json.load(f)
            result,_ = Stacking(tools=tools, top_n=topN, tool_number=tool_number,train_data=train_data,
                                train_data_number=train_data_number,task=task,query=task_query)._run()
            final_agent,wo = generator.generate(result[0]['tool'])
            print('\n\033[31m ----Final Results---- \033[0m\n')
            print(f"\033[34m The best performing task on the training set is {result[0]['tool']} , with a score of {result[0]['score']} . Next, we run it on the {task} task test set. \033[0m")
    
        with open('./Dataset/Molecule_Design/test.json','r',encoding='utf-8')    as f:
            test_data = json.load(f)
        # with open("./Result/Stacking/Query2SMILES/[['ChemDFM_0', 'Name2SMILES_1'], 'ChemDFM_0']_5_2_10.json",'r',encoding='utf-8')    as f:
            # test_data = json.load(f)
        # Ensure result directory exists
        os.makedirs(f"./Result/Stacking/{task}", exist_ok=True)
        for i in tqdm(test_data):
            start_time = time.time()
            smiles = i['SMILES']
            description = i['description']
            query = task_query + description 
            if not wo:
                final_answer,all_tokens=final_agent.test_run(query,debug=debug)
            else:
                final_answer,all_tokens = final_agent.wo_run(query)

            end_time = time.time()
            # i['times']=times
            # i['used']=used
            i['answer'] = final_answer
            i['all_tokens'] = all_tokens
            i['time']=round(end_time - start_time, 3)
            blue2 = calculate_BLEU(final_answer,smiles,2)
            print('Final answer:'+ final_answer)
            print('Blue2:'+ str(blue2))
            i['exact'] = calculate_exact(final_answer,smiles)
            i['blue-2'] = blue2
            i['Dis'] = calculate_dis(final_answer,smiles)
            i['Validity'] = calculate_Validity(final_answer)
            i['MACCS'],i['RDK'],i['Morgan']=calculate_FTS(final_answer,smiles)
            time.sleep(5)
            score += blue2
            try:
                with open(f"./Result/Stacking/{task}/{result[0]['tool']}_{topN}_{tool_number}_{train_data_number}.json",'w',encoding='utf-8') as f:
                    json.dump(test_data,f,ensure_ascii=False,indent=4)
            except:
                with open(f"./Result/Stacking/{task}/{str(test_agent)}_{topN}_{tool_number}_{train_data_number}.json",'w',encoding='utf-8') as f:
                    json.dump(test_data,f,ensure_ascii=False,indent=4)   
        final_score = score/len(test_data)
        print(f"Exact: {calculate_avg(test_data,'exact')}")
        print(f"Blue-2: {final_score}")
        print(f"Dis: {calculate_avg(test_data,'Dis')}")
        print(f"Validity: {calculate_avg(test_data,'Validity')}")
        print(f"MACCS: {calculate_avg(test_data,'MACCS')}")
        print(f"RDK: {calculate_avg(test_data,'RDK')}")
        print(f"Morgan: {calculate_avg(test_data,'Morgan')}")
    elif task=='Molecule_captioning':
        if not no_train:
            with open(f'./Dataset/Molecule_captioning/train.json','r',encoding='utf-8')    as f:
                train_data = json.load(f)
            result,_ = Stacking(tools=tools, top_n=topN, tool_number=tool_number,train_data=train_data,
                                train_data_number=train_data_number,task=task,query=task_query)._run()
            final_agent,wo = generator.generate(result[0]['tool'])
            print('\n\033[31m ----Final Results---- \033[0m\n')
            print(f"\033[34m The best performing task on the training set is {result[0]['tool']} , with a score of {result[0]['score']} . Next, we run it on the {task} task test set. \033[0m")

        with open('./Dataset/Molecule_captioning/test.json','r',encoding='utf-8')    as f:
            test_data = json.load(f)
        # Ensure result directory exists
        os.makedirs(f"./Result/Stacking/{task}", exist_ok=True)
        for i in tqdm(test_data):
            start_time = time.time()
            smiles = i['SMILES']
            description = i['description']
            query = task_query + smiles 
            if not wo:
                final_answer,all_tokens= final_agent.test_run(query,debug=debug)
            else:
                final_answer,all_tokens = final_agent.wo_run(query)

            end_time = time.time()
            i['answer'] = final_answer
            i['all_tokens'] = all_tokens
            i['time']=round(end_time - start_time, 3)
            blue2 = calculate_BLEU(final_answer,description,2)
            print('Final answer:'+ final_answer)
            print('Blue2:'+ str(blue2))
            i['bleu_2'] = blue2
            i['bleu_4'] = calculate_BLEU(final_answer,description,4)
            i['rouge_2'],i['rouge_4'],i['rouge_L'] = calculate_rouge(final_answer,description)
            i['meteor'] = calculate_meteor(final_answer,description)
            time.sleep(5)
            score += blue2
            try:
                with open(f"./Result/Stacking/{task}/{result[0]['tool']}_{topN}_{tool_number}_{train_data_number}.json",'w',encoding='utf-8') as f:
                    json.dump(test_data,f,ensure_ascii=False,indent=4)
            except:
                with open(f"./Result/Stacking/{task}/{str(test_agent)}_{topN}_{tool_number}_{train_data_number}.json",'w',encoding='utf-8') as f:
                    json.dump(test_data,f,ensure_ascii=False,indent=4)   
        final_score = score/len(test_data)
        print(f"Bleu_2: {final_score}")
        print(f"Bleu_4: {calculate_avg(test_data,'bleu_4')}")
        print(f"rouge_2: {calculate_avg(test_data,'rouge_2')}")
        print(f"rouge_4: {calculate_avg(test_data,'rouge_4')}")
        print(f"rouge_L: {calculate_avg(test_data,'rouge_L')}")
        print(f"meteor: {calculate_avg(test_data,'meteor')}")

    elif task == 'MATH-500':
        if not no_train:
            with open(f'./Dataset/MATH-500/train.json','r',encoding='utf-8') as f:
                train_data = json.load(f)
            result,_ = Stacking(tools=tools, top_n=topN, tool_number=tool_number,train_data=train_data,
                                train_data_number=train_data_number,task=task,query=task_query)._run()
            final_agent,wo = generator.generate(result[0]['tool'])
            print('\n\033[31m ----Final Results---- \033[0m\n')
            print(f"\033[34m The best performing task on the training set is {result[0]['tool']} , with a score of {result[0]['score']} . Next, we run it on the {task} task test set. \033[0m")

        with open('./Dataset/MATH-500/test.json','r',encoding='utf-8') as f:
            test_data = json.load(f)
        # Ensure result directory exists
        os.makedirs(f"./Result/Stacking/{task}", exist_ok=True)
        for i in tqdm(test_data):
            start_time = time.time()
            problem = i['problem']
            answer = i['answer']
            if not wo:
                query = task_query["query_template_agent"].format(Question=problem)
                final_answer,all_tokens= final_agent.test_run(query,debug=debug)
            else:
                query = task_query["query_template_tool"].format(Question=problem)
                final_answer,all_tokens = final_agent.wo_run(query)

            end_time = time.time()
            i['model_answer'] = final_answer
            i['all_tokens'] = all_tokens
            i['time']=round(end_time - start_time, 3)
            match = re.search(task_query["answer_pattern"], final_answer)
            extracted_answer = match.group(1) if match else None
            i["extracted_answer"] = extracted_answer
            exact_match = 1.0 if llm_as_a_judge(answer, extracted_answer) else 0.0
            print('Final answer: ' + (extracted_answer or "N/A"))
            print('Exact Match: ' + str(exact_match))
            i['exact_match'] = exact_match
            time.sleep(5)
            score += exact_match
            try:
                with open(f"./Result/Stacking/{task}/{result[0]['tool']}_{topN}_{tool_number}_{train_data_number}.json",'w',encoding='utf-8') as f:
                    json.dump(test_data,f,ensure_ascii=False,indent=4)
            except:
                with open(f"./Result/Stacking/{task}/{str(test_agent)}_{topN}_{tool_number}_{train_data_number}.json",'w',encoding='utf-8') as f:
                    json.dump(test_data,f,ensure_ascii=False,indent=4)
        final_score = score/len(test_data)
        print(f"Exact Match Accuracy: {final_score}")

    elif task == 'GPQA':
        if not no_train:
            with open(f'./Dataset/GPQA/train.json','r',encoding='utf-8') as f:
                train_data = json.load(f)
            result,_ = Stacking(tools=tools, top_n=topN, tool_number=tool_number,train_data=train_data,
                                train_data_number=train_data_number,task=task,query=task_query)._run()
            final_agent,wo = generator.generate(result[0]['tool'])
            print('\n\033[31m ----Final Results---- \033[0m\n')
            print(f"\033[34m The best performing task on the training set is {result[0]['tool']} , with a score of {result[0]['score']} . Next, we run it on the {task} task test set. \033[0m")

        with open('./Dataset/GPQA/test.json','r',encoding='utf-8') as f:
            test_data = json.load(f)
        # Ensure result directory exists
        os.makedirs(f"./Result/Stacking/{task}", exist_ok=True)

        # Letter to index mapping
        LETTER_TO_INDEX = {"A": 0, "B": 1, "C": 2, "D": 3}

        for i in tqdm(test_data):
            start_time = time.time()
            question = i['question']
            correct_index = i['correct_index']

            # Build query with question and choices
            if not wo:
                query = task_query["query_template_agent"].format(
                    Question=question,
                    ChoiceA=i['choice1'],
                    ChoiceB=i['choice2'],
                    ChoiceC=i['choice3'],
                    ChoiceD=i['choice4']
                )
                final_answer,all_tokens= final_agent.test_run(query,debug=debug)
            else:
                query = task_query["query_template_tool"].format(
                    Question=question,
                    ChoiceA=i['choice1'],
                    ChoiceB=i['choice2'],
                    ChoiceC=i['choice3'],
                    ChoiceD=i['choice4']
                )
                final_answer,all_tokens = final_agent.wo_run(query)

            end_time = time.time()
            i['model_answer'] = final_answer
            i['all_tokens'] = all_tokens
            i['time']=round(end_time - start_time, 3)

            # Extract answer using pattern
            match = re.search(task_query["answer_pattern"], final_answer)
            extracted_answer = match.group(1).strip() if match else None
            i["extracted_answer"] = extracted_answer

            # Convert extracted answer to index (handle both letter and full text)
            predicted_index = None
            if extracted_answer:
                # Remove parentheses and markdown asterisks: "Answer: (D)" -> "Answer: D", "**Answer: C**" -> "Answer: C"
                extracted_answer_clean = extracted_answer.replace('(', '').replace(')', '').replace('*', '').strip()

                # Try to extract letter (A/B/C/D) from answer - case insensitive
                letter_match = re.search(r'\b([A-Da-d])\b', extracted_answer_clean)
                if letter_match:
                    predicted_index = LETTER_TO_INDEX.get(letter_match.group(1).upper())

            # Calculate exact match
            exact_match = 1.0 if predicted_index == correct_index else 0.0
            print(f'Extracted answer: {extracted_answer or "N/A"}')
            print(f'Predicted index: {predicted_index}, Correct index: {correct_index}')
            print(f'Exact Match: {exact_match}')
            i['predicted_index'] = predicted_index
            i['exact_match'] = exact_match
            time.sleep(5)
            score += exact_match

            try:
                with open(f"./Result/Stacking/{task}/{result[0]['tool']}_{topN}_{tool_number}_{train_data_number}.json",'w',encoding='utf-8') as f:
                    json.dump(test_data,f,ensure_ascii=False,indent=4)
            except:
                with open(f"./Result/Stacking/{task}/{str(test_agent)}_{topN}_{tool_number}_{train_data_number}.json",'w',encoding='utf-8') as f:
                    json.dump(test_data,f,ensure_ascii=False,indent=4)

        final_score = score/len(test_data)
        print(f"Exact Match Accuracy: {final_score}")

    elif "MolecularPropertyPrediction" in task:
        task_name = task.split('_')[1]
        UniMol.set_task(task_name)

        if not no_train:
            with open(f'./Dataset/MolecularPropertyPrediction/{task_name}/train.json','r',encoding='utf-8')    as f:
                train_data = json.load(f)
            
            result,_ = Stacking(tools=tools, top_n=topN, tool_number=tool_number,train_data=train_data,
                                train_data_number=train_data_number,task=task,query=task_query)._run()        
            final_agent,wo = generator.generate(result[0]['tool'])
        
        with open(f'./Dataset/MolecularPropertyPrediction/{task_name}/test.json','r',encoding='utf-8')    as f:
            test_data = json.load(f)
        # Ensure result directory exists
        os.makedirs(f"./Result/Stacking/{task}", exist_ok=True)
        for i in tqdm(test_data):
            start_time = time.time()
            smiles = i['SMILES']
            gold_answer = i['gold_answer']
            query = task_query + smiles 
            if not wo:
                final_answer,all_tokens= final_agent.test_run(query,debug=debug)
            else:
                final_answer,all_tokens = final_agent.wo_run(query)

            end_time = time.time()
            i['answer'] = final_answer
            i['all_tokens'] = all_tokens
            i['time']=round(end_time - start_time, 3)
            print('Final answer:'+ final_answer)
            time.sleep(5)
            try:
                with open(f"./Result/Stacking/{task}/{result[0]['tool']}_{topN}_{tool_number}_{train_data_number}.json",'w',encoding='utf-8') as f:
                    json.dump(test_data,f,ensure_ascii=False,indent=4)
            except:
                with open(f"./Result/Stacking/{task}/{str(test_agent)}_{topN}_{tool_number}_{train_data_number}.json",'w',encoding='utf-8') as f:
                    json.dump(test_data,f,ensure_ascii=False,indent=4)   
        y_true = [1 if i['gold_answer']=='Yes' else 0 for i in test_data]
        y_pred = [1 if i['answer']=='Yes' else 0 for i in test_data]
        fpr, tpr, thresholds = roc_curve(y_true, y_pred)
        final_score = auc(fpr, tpr)
        # final_score = f1_score(y_true, y_pred,zero_division=1.0)
        print(f"\033[34m The score on the {task} task test set is:'{final_score}'\033[0m")

    elif task == "ReactionPrediction":
        if not no_train:
            with open(f'./Dataset/ReactionPrediction/train.json','r',encoding='utf-8')    as f:
                train_data = json.load(f)
            result,_ = Stacking(tools=tools, top_n=topN, tool_number=tool_number,train_data=train_data,
                                train_data_number=train_data_number,task=task,query=task_query)._run()
            final_agent,wo = generator.generate(result[0]['tool'])
            print('\n\033[31m ----Final Results---- \033[0m\n')
            print(f"\033[34m The best performing task on the training set is {result[0]['tool']} , with a score of {result[0]['score']} . Next, we run it on the {task} task test set. \033[0m")
            
        with open('./Dataset/ReactionPrediction/test.json','r',encoding='utf-8')    as f:
            test_data = json.load(f)
        for i in tqdm(test_data):
            start_time = time.time()
            smiles = i['SMILES']
            reaction = i['reaction']
            query = task_query + reaction 
            if not wo:
                final_answer,all_tokens= final_agent.test_run(query,debug=debug)
            else:
                final_answer,all_tokens = final_agent.wo_run(query)

            end_time = time.time()
            i['answer'] = final_answer            
            i['all_tokens'] = all_tokens
            i['time']=round(end_time - start_time, 3)
            blue2 = calculate_BLEU(final_answer,smiles,2)
            print('Final answer:'+ final_answer)
            print('Blue2:'+ str(blue2))
            i['bleu_2'] = blue2
            time.sleep(5)
            score += blue2
            try:
                with open(f"./Result/Stacking/{task}/{result[0]['tool']}_{topN}_{tool_number}_{train_data_number}.json",'w',encoding='utf-8') as f:
                    json.dump(test_data,f,ensure_ascii=False,indent=4)
            except:
                with open(f"./Result/Stacking/{task}/{str(test_agent)}_{topN}_{tool_number}_{train_data_number}.json",'w',encoding='utf-8') as f:
                    json.dump(test_data,f,ensure_ascii=False,indent=4)   
        final_score = score/len(test_data)
        print(f"\033[34m The score on the {task} task test set is:'{final_score}'\033[0m")
        
    try:
        now = datetime.now()
        text_content = str(result)
        os.makedirs('./log', exist_ok=True)
        with open(f'./log/{task}_{now}.txt', 'w', encoding='utf-8') as file:
            file.write(text_content)
    except:
        os.makedirs('./log', exist_ok=True)
        with open(f'./log/{task}_{now}.txt', 'w', encoding='utf-8') as file:
            file.write(str(final_score))

if __name__ == '__main__':
    main()







