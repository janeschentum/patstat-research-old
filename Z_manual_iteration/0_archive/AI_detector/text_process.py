from tqdm import trange,tqdm
import re
from nltk.corpus import stopwords,wordnet
from nltk.stem import WordNetLemmatizer
from nltk import word_tokenize, pos_tag
import torch
import random
import pandas as pd

wnl = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# 获取单词的词性
def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return None

def get_tokenization_text(text):
    tokens = word_tokenize(str(text).lower())
    tagged_sent = pos_tag(tokens) 
    lemmas_sent = []
    for tag in tagged_sent:
        wordnet_pos = get_wordnet_pos(tag[1]) or wordnet.NOUN
        word_af_wnl = wnl.lemmatize(tag[0], pos=wordnet_pos)
        if word_af_wnl not in stop_words and not re.findall(r'[^a-z]',word_af_wnl) and len(word_af_wnl) >= 2:
            lemmas_sent.append(word_af_wnl)
    return lemmas_sent

# 分词主进程
def get_tokenization_texts(text_data):
    res_text_data = []
    for text in tqdm(text_data):
        lemmas_sent = get_tokenization_text(text)
        res_text_data.append(lemmas_sent)
    return res_text_data

# 简单分词
def get_easy_tokenization_texts(text_data):
    res_text_data = []
    for text in tqdm(text_data):
        lemmas_sent = str(text).split(' ')
        res_text_data.append(lemmas_sent)
    return res_text_data

# 字典类的定义
class Dictionary():
    def __init__(self, token_texts):
        super(Dictionary, self).__init__()
        self.token_ids = dict()
        self.id_tokens = dict()
        self.length = 1
        for text in tqdm(token_texts):
            for word in text:
                if word not in self.token_ids:
                    self.token_ids[word] = self.length
                    self.id_tokens[self.length] = word
                    self.length += 1
        
    def tokenization(self, token_texts):
        texts_as_numbers = []
        for text in tqdm(token_texts):
            text_as_numbers = []
            for word in text:
                try:
                    text_as_numbers.append(self.token_ids[word])
                except:
                    print(f'该词未出现在dictionary: {word}')
            texts_as_numbers.append(text_as_numbers)
        return texts_as_numbers

# 去除单词数量少于一定数目的文本
def filter_minum(texts_as_numbers, *args,len_minum = 40):
    for lst in args:
        assert len(texts_as_numbers) == len(lst), "各变量样本数目应当相等！"
    texts_as_numbers_new = []
    lsts_other_new = [[] for _ in range(len(args))] 
    for i in trange(len(texts_as_numbers)):
        text = texts_as_numbers[i]
        if len(text) >= len_minum:
            texts_as_numbers_new.append(text)
            j = 0
            for lst in args:
                lsts_other_new[j].append(lst[i])
                j += 1
    return texts_as_numbers_new,lsts_other_new

# 文本数目标准化
def padding_intercept(texts_as_numbers, std_len = 150, res_length = False, res_masks = False):
    lengths = []
    masks = []
    for i in trange(len(texts_as_numbers)):
        text = texts_as_numbers[i]
        len_text = len(text)
        if len_text < std_len:
            texts_as_numbers[i].extend([0] * (std_len - len_text))
            if res_length:
                lengths.append(len_text)
            if res_masks:
                masks.append([1]*len_text + [0]*(std_len - len_text))
        else:
            texts_as_numbers[i] = text[:std_len]
            if res_length:
                lengths.append(std_len)
            if res_masks:
                masks.append([1]*std_len)
    return texts_as_numbers,lengths,masks

# 数据tensor化
def transfer_tensor(*args):
    assert len(args) > 0, "变量数目不能小于1！"
    length = len(args[0])
    for lst in args:
        assert length == len(lst), "各变量样本数目应当相等！"
    for i in trange(length):
        for lst in args:
            lst[i] = torch.tensor(lst[i])
    return args

# 划分训练集测试集
def split_train_test(*args, test_size = 0.2, random_state = 42):
    assert len(args) > 0, "变量数目不能小于1！"
    length = len(args[0])
    for lst in args:
        assert length == len(lst), "各变量样本数目应当相等！"
        
    random.seed(random_state)
    locations = [i for i in range(length)]
    test_locations = []
    train_locations = []
    for i in tqdm(locations):
        if random.random() >= test_size:
            train_locations.append(i)
        else:
            test_locations.append(i)
    res_lsts = [[lst[i] for i in train_locations] for lst in args] + [[lst[i] for i in test_locations] for lst in args]
    return res_lsts

# 让label向量化
def get_labels_vector(labels, dic_AI_strong_related_cpc):
    res_labels = []
    for cpcs in tqdm(labels):
        label_tmp = []
        for cpc in dic_AI_strong_related_cpc:
            if cpc in cpcs:
                label_tmp.append(1)
            else:
                label_tmp.append(0)
        res_labels.append(label_tmp)
    return res_labels

# 计算真正例、假负例和假正例（注：predicted, labels需要时tensor类型）
def calculate_metrics(predicted, labels):
    TP = torch.sum((predicted == 1) & (labels == 1)).item()
    FN = torch.sum((predicted == 0) & (labels == 1)).item()
    FP = torch.sum((predicted == 1) & (labels == 0)).item()
    TN = torch.sum((predicted == 0) & (labels == 0)).item()
    return TP,FN,FP,TN

def bulid_df_training_record_binary_classification():
    df = pd.DataFrame(columns = ['project_name','epoch',
                                 'train_loss',
                                 'train_accuracy','train_precision','train_recall','train_F1',
                                 'test_loss',
                                 'test_accuracy','test_precision','test_recall','test_F1','test_AUC'])
    return df

def bulid_df_training_record_ML_classification():
    df = pd.DataFrame(columns = ['project_name','epoch',
                                 'train_loss',
                                 'train_micro_accuracy','train_macro_accuracy',
                                 'train_micro_precision','train_macro_precision',
                                 'train_micro_recall','train_macro_recall',
                                 'train_micro_F1', 'train_macro_F1',
                                 'test_loss',
                                 'test_micro_accuracy','test_macro_accuracy',
                                 'test_micro_precision','test_macro_precision',
                                 'test_micro_recall','test_macro_recall',
                                 'test_micro_F1', 'test_macro_F1'
                                 ])
    return df

def record_training(df, dic):
    assert set(dic.keys()) == set(df.columns),'输入数据的变量组必须与数据表的变量组相等！'
    df = pd.concat([df, pd.DataFrame(dic)], ignore_index=True)
    return df

def calculate_index(new_row,**kwargs):
    assert set(kwargs.keys()) <= set(new_row.keys()),'输入数据的变量组必须是new_row的变量组的子集！'
    for key in kwargs:
        new_row[key].append(kwargs[key])
        assert len(new_row[key]) == 1,'不允许new_row单个变量的取值个数大于1！'
    return new_row

