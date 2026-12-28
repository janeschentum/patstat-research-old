"""
此文件用以对原始文本进行分词（根据textblob），并将分词结果转化为词袋（根据AI关键词）
"""

import pandas as pd
from textblob import TextBlob
from tqdm import tqdm
import numpy as np


def textblob_tokenizer(str_input):
    """
    根据textblob进行分词
    """
    blob = TextBlob(str(str_input).lower())
    tokens = blob.words
    words = [token.stem() for token in tokens]
    return words

def get_dic_AI_word(Path_AI_Ketwords):
    """
    构建AI关键词字典
    """
    df_AI_words = pd.read_excel(Path_AI_Ketwords)
    dic_AI_word = dict()
    i = 0
    for words in df_AI_words['Keywords'].to_list():
        for word in textblob_tokenizer(words):
            if word not in dic_AI_word and word:   
                dic_AI_word[word] = i
                i+=1
    return dic_AI_word

def get_AI_word_bag(words, dic_AI_word):
    if not words:
        return [0] * len(dic_AI_word)
    lst_isin = [0] * len(dic_AI_word)
    for word in words:
        try:
            lst_isin[dic_AI_word[word]] = 1
        except:
            pass
    return lst_isin

def trans_texts2AI_word_bag(text_data, labels, dic_AI_word):
    tokenized_data = []
    labels_data = []
    for i in tqdm(range(len(text_data))):
        text = text_data[i]
        words = textblob_tokenizer(text) 
        res_lst = get_AI_word_bag(words, dic_AI_word)
        if res_lst:
            tokenized_data.append(res_lst)
            labels_data.append(labels[i])
    return tokenized_data,labels_data