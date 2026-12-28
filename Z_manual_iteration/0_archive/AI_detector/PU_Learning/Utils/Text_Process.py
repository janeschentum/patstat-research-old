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
def get_tokenization_texts(text_data, disable_tqdm=False):
    res_text_data = []
    for text in tqdm(text_data, disable=disable_tqdm):
        lemmas_sent = get_tokenization_text(text)
        res_text_data.append(lemmas_sent)
    return res_text_data

# 简单分词
def get_easy_tokenization_texts(text_data, disable_tqdm=False):
    res_text_data = []
    for text in tqdm(text_data, disable=disable_tqdm):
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
        
    def tokenization(self, token_texts, disable_tqdm=False):
        texts_as_numbers = []
        for text in tqdm(token_texts, disable=disable_tqdm):
            text_as_numbers = []
            for word in text:
                try:
                    text_as_numbers.append(self.token_ids[word])
                except:
                    # print(f'该词未出现在dictionary: {word}')
                    pass
            texts_as_numbers.append(text_as_numbers)
        return texts_as_numbers

# 去除单词数量少于一定数目的文本
def filter_minum(texts_as_numbers, *args, len_minum = 40, disable_tqdm = False):
    for lst in args:
        assert len(texts_as_numbers) == len(lst), "各变量样本数目应当相等！"
    texts_as_numbers_new = []
    lsts_other_new = [[] for _ in range(len(args))] 
    for i in trange(len(texts_as_numbers), disable=disable_tqdm):
        text = texts_as_numbers[i]
        if len(text) >= len_minum:
            texts_as_numbers_new.append(text)
            j = 0
            for lst in args:
                lsts_other_new[j].append(lst[i])
                j += 1
    return texts_as_numbers_new,lsts_other_new

# 文本数目标准化
def padding_intercept(
        texts_as_numbers, 
        std_len = 150, 
        res_length = False, 
        res_masks = False, 
        disable_tqdm=False
        ):
    lengths = []
    masks = []
    for i in trange(len(texts_as_numbers), disable=disable_tqdm):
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
def transfer_tensor(*args, disable_tqdm=False):
    assert len(args) > 0, "变量数目不能小于1！"
    length = len(args[0])
    for lst in args:
        assert length == len(lst), "各变量样本数目应当相等！"
    for i in trange(length, disable=disable_tqdm):
        for lst in args:
            lst[i] = torch.tensor(lst[i])
    return args

# 让label向量化
def get_labels_vector(labels, dic_AI_strong_related_cpc, disable_tqdm=False):
    res_labels = []
    for cpcs in tqdm(labels, disable=disable_tqdm):
        label_tmp = []
        for cpc in dic_AI_strong_related_cpc:
            if cpc in cpcs:
                label_tmp.append(1)
            else:
                label_tmp.append(0)
        res_labels.append(label_tmp)
    return res_labels


