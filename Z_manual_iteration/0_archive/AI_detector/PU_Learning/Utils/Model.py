"""
本文件用于定义模型及其子模块
规定：
（1）每个模型都必须定义Training() Testing()函数
（2）Training函数不返回任何值，Testing函数返回预测的probs
（3）每个模型都必须初始化其
"""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from tqdm import trange,tqdm
import torch.nn.functional as F
from Utils.Text_Process import wnl,stop_words,get_wordnet_pos,get_tokenization_text,get_easy_tokenization_texts,get_tokenization_texts,Dictionary,filter_minum,padding_intercept,transfer_tensor,get_labels_vector
from transformers import BertTokenizer, BertModel,BertForSequenceClassification
from .Evaluation import cal_metri
from torch import optim
from .AI_keywords_bow import get_dic_AI_word, trans_texts2AI_word_bag, textblob_tokenizer, get_AI_word_bag
from sklearn.ensemble import RandomForestClassifier

# 模型定义

# 深度学习模型
class CNNTextClassifier(nn.Module):
    def __init__(
            self,
            embedding_dim, 
            num_filters, 
            filter_sizes, 
            hidden_dim,
            Dataset_,
            Dict,
            device,
            ):
        super(CNNTextClassifier, self).__init__()
        
        self.Dataset=Dataset_
        self.Dict=Dict
        self.device=device

        # 定义损失函数
        self.loss=nn.BCELoss()
        
        '''
        以上对象为通用模块，必须被包含！
        Dict为字典，用作在Test中的分词
        '''

        # Embedding层
        self.embedding = nn.Embedding(Dict.length, embedding_dim)
        
        # 卷积层
        self.convs = nn.ModuleList([
            nn.Conv2d(in_channels=1, out_channels=num_filters, kernel_size=(fs, embedding_dim)) 
            for fs in filter_sizes
        ])
        
        # 全连接层
        self.fc = nn.Sequential(nn.ReLU(),
                                nn.Linear(len(filter_sizes) * num_filters, hidden_dim),
                                nn.ReLU(),
                                nn.Linear(hidden_dim, hidden_dim),
                                nn.ReLU(),
                                nn.Linear(hidden_dim, 1),
                                nn.Sigmoid()
                               )
        
        # Dropout层
        self.dropout = nn.Dropout(p = 0.1)
        
    def forward(self, text):
        # text: [batch_size, seq_len]
        
        # 嵌入文本
        embedded = self.embedding(text)  # embedded: [batch_size, seq_len, embedding_dim]
        
        # 将嵌入的文本扩展一个维度，以便与卷积层匹配
        embedded = embedded.unsqueeze(1)  # embedded: [batch_size, 1, seq_len, embedding_dim]
        
        # 经过卷积层和ReLU激活函数
        conved = [F.relu(conv(embedded)).squeeze(3) for conv in self.convs]  # conved[i]: [batch_size, num_filters, seq_len - filter_sizes[i] + 1]
        
        # 经过最大池化层
        pooled = [F.max_pool1d(conv, conv.shape[2]).squeeze(2) for conv in conved]  # pooled[i]: [batch_size, num_filters]
        
        # 将所有池化层的结果拼接起来
        cat = self.dropout(torch.cat(pooled, dim=1))  # cat: [batch_size, len(filter_sizes) * num_filters]
        
        # 经过全连接层
        output = self.fc(cat)  # output: [batch_size, 1]
        
        return output[:,0]

    def Training(self, loader_train, optimizer, epoches):
        # 训练模型
        self.train()
        for epoch in range(epoches):
            Total_loss=0
            for batch_data, batch_labels, _, _ in tqdm(loader_train):
                batch_data = batch_data.to(self.device)
                batch_labels = batch_labels.to(self.device)

                optimizer.zero_grad()
                outputs = self(batch_data)
                loss = self.loss(outputs, batch_labels.float())
                loss.backward()
                optimizer.step()

                Total_loss+=loss.item()
            print(f'Total_loss: {Total_loss}')

    def Testing(self, loader_test, thold=0.5):
        probs_pred=[]
        probs_gt=[]
        self.eval()
        with torch.no_grad():
            for batch_data, batch_labels in tqdm(loader_test):
                batch_token_texts = get_tokenization_texts(batch_data, disable_tqdm=True)

                batch_texts_as_numbers = self.Dict.tokenization(batch_token_texts, disable_tqdm=True)

                batch_texts_as_numbers = [i if i else [21] for i in batch_texts_as_numbers]

                batch_texts_as_numbers,_,_ = padding_intercept(
                    batch_texts_as_numbers, 
                    std_len = 300, 
                    res_length = False, 
                    res_masks = False,
                    disable_tqdm=True
                    )

                batch_texts_as_numbers = torch.tensor(batch_texts_as_numbers).to(self.device)
                
                probs=self(batch_texts_as_numbers)

                probs_pred.append(probs.cpu())
                probs_gt.append(batch_labels.cpu())
            probs_pred = torch.cat(probs_pred)
            probs_gt = torch.cat(probs_gt)

        return cal_metri(probs_gt, probs_pred, thold)

class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias = False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias = False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size() # [batch_size, num_filters]
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class SENet(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,reduction=32):
        super(SENet, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.se = SELayer(out_channels, reduction=reduction)

    def forward(self, x):
        x = self.conv1(x) # [batch_size, num_filters,seq_len-fs+1, 1]
        x = self.bn1(x) 
        x = self.relu(x)
        x = self.se(x)
        return x
    
class CNNTextClassifier_CA(nn.Module):
    def __init__(
            self,
            embedding_dim, 
            num_filters, 
            filter_sizes, 
            hidden_dim,
            Dataset_,
            Dict,
            device,
            ):
        super(CNNTextClassifier_CA, self).__init__()
        
        self.Dataset=Dataset_
        self.Dict=Dict
        self.device=device

        # 定义损失函数
        weights = torch.tensor([0.7,0.3],device = device)
        self.loss=nn.CrossEntropyLoss(weight=weights)
        
        '''
        以上对象为通用模块，必须被包含！
        Dict为字典，用作在Test中的分词
        '''

        # Embedding层
        self.embedding = nn.Embedding(Dict.length, embedding_dim)
        
        # 卷积层
        self.convs = nn.ModuleList([
            SENet(in_channels=1, out_channels=num_filters, kernel_size=(fs, embedding_dim)) 
            for fs in filter_sizes
        ])
        
        # Dropout层
        self.dropout = nn.Dropout(p = 0.1)
        
        self.fc = nn.Sequential(nn.ReLU(),
                                nn.Linear(len(filter_sizes) * num_filters, hidden_dim),
                                nn.ReLU(),
                                nn.Linear(hidden_dim, hidden_dim),
                                nn.ReLU(),
                                nn.Linear(hidden_dim, 2)
                                )
        
    def forward(self, text):
        # text: [batch_size, seq_len]
        
        # 嵌入文本
        embedded = self.embedding(text)  # embedded: [batch_size, seq_len, embedding_dim]
        
        # 将嵌入的文本扩展一个维度，以便与卷积层匹配
        embedded = embedded.unsqueeze(1)  # embedded: [batch_size, 1, seq_len, embedding_dim]
        
        # 经过卷积层和ReLU激活函数
        conved = [F.relu(conv(embedded)).squeeze(3) for conv in self.convs]  # conved[i]: [batch_size, num_filters, seq_len - filter_sizes[i] + 1]
        
        # 经过最大池化层
        pooled = [F.max_pool1d(conv, conv.shape[2]).squeeze(2) for conv in conved]  # pooled[i]: [batch_size, num_filters]
        
        # 将所有池化层的结果拼接起来
        cat = self.dropout(torch.cat(pooled, dim=1))  # cat: [batch_size, len(filter_sizes) * num_filters]
        
        # 经过全连接层
        output = self.fc(cat)  # output: [batch_size, output_dim]
        
        return output

    def Training(self, loader_train, optimizer, epoches):
        # 训练模型
        self.train()
        for epoch in range(epoches):
            Total_loss=0
            for batch_data, batch_labels, _, _ in tqdm(loader_train):
                batch_data = batch_data.to(self.device)
                batch_labels = batch_labels.to(self.device)

                optimizer.zero_grad()
                outputs = self(batch_data)
                loss = self.loss(outputs, batch_labels)
                loss.backward()
                optimizer.step()

                Total_loss+=loss.item()
            print(f'Total_loss: {Total_loss}')

    def Testing(self, loader_test, thold=0.5):
        probs_pred=[]
        probs_gt=[]
        self.eval()
        with torch.no_grad():
            for batch_data, batch_labels in tqdm(loader_test):
                batch_token_texts = get_tokenization_texts(batch_data, disable_tqdm=True)

                batch_texts_as_numbers = self.Dict.tokenization(batch_token_texts, disable_tqdm=True)

                batch_texts_as_numbers = [i if i else [21] for i in batch_texts_as_numbers]

                batch_texts_as_numbers,_,_ = padding_intercept(
                    batch_texts_as_numbers, 
                    std_len = 300, 
                    res_length = False, 
                    res_masks = False,
                    disable_tqdm=True
                    )

                batch_texts_as_numbers = torch.tensor(batch_texts_as_numbers).to(self.device)
                
                probs=torch.softmax(self(batch_texts_as_numbers),dim=-1)[:,1]

                probs_pred.append(probs.cpu())
                probs_gt.append(batch_labels.cpu())
            probs_pred = torch.cat(probs_pred)
            probs_gt = torch.cat(probs_gt)

        return cal_metri(probs_gt, probs_pred, thold)

class CNNTextClassifier_CA_PatentBert(nn.Module):
    def __init__(
            self,
            EncoderPath,
            embedding_dim, 
            num_filters, 
            filter_sizes, 
            hidden_dim,
            Dataset_,
            Dict,
            device,
            ):
        super(CNNTextClassifier_CA_PatentBert, self).__init__()
        
        self.Dataset=Dataset_
        self.Dict=Dict
        self.device=device

        # 定义损失函数
        weights = torch.tensor([0.7,0.3],device = device)
        self.loss=nn.CrossEntropyLoss(weight=weights)
        
        '''
        以上对象为通用模块，必须被包含！
        Dict为字典，用作在Test中的分词
        '''

        # Embedding层
        # self.embedding = nn.Embedding(Dict.length, embedding_dim)
        self.tokenizer = BertTokenizer.from_pretrained(EncoderPath, max_length=512,model_max_length=512)
        self.embedding = BertModel.from_pretrained(EncoderPath).to(device)
        self.fc1 = nn.Linear(self.embedding.config.hidden_size, embedding_dim)
        
        for param in self.embedding.parameters():
            param.requires_grad = False

        # 卷积层
        self.convs = nn.ModuleList([
            SENet(in_channels=1, out_channels=num_filters, kernel_size=(fs, embedding_dim)) 
            for fs in filter_sizes
        ])
        
        # Dropout层
        self.dropout = nn.Dropout(p = 0.1)
        
        self.fc = nn.Sequential(nn.ReLU(),
                                nn.Linear(len(filter_sizes) * num_filters, hidden_dim),
                                nn.ReLU(),
                                nn.Linear(hidden_dim, hidden_dim),
                                nn.ReLU(),
                                nn.Linear(hidden_dim, 2)
                                )
        
    def forward(self, text):
        # text: [batch_size, seq_len]
        
        # 嵌入文本
        inputs = self.tokenizer(text, truncation=True, padding=True, return_tensors='pt').to(self.device)
        embedded = self.fc1(self.embedding(**inputs).last_hidden_state)  # embedded: [batch_size, seq_len, embedding_dim]
        
        # 将嵌入的文本扩展一个维度，以便与卷积层匹配
        embedded = embedded.unsqueeze(1)  # embedded: [batch_size, 1, seq_len, embedding_dim]
        
        # 经过卷积层和ReLU激活函数
        conved = [F.relu(conv(embedded)).squeeze(3) for conv in self.convs]  # conved[i]: [batch_size, num_filters, seq_len - filter_sizes[i] + 1]
        
        # 经过最大池化层
        pooled = [F.max_pool1d(conv, conv.shape[2]).squeeze(2) for conv in conved]  # pooled[i]: [batch_size, num_filters]
        
        # 将所有池化层的结果拼接起来
        cat = self.dropout(torch.cat(pooled, dim=1))  # cat: [batch_size, len(filter_sizes) * num_filters]
        
        # 经过全连接层
        output = self.fc(cat)  # output: [batch_size, output_dim]
        
        return output

    def Training(self, loader_train, optimizer, epoches):
        # 训练模型
        self.train()
        for epoch in range(epoches):
            Total_loss=0
            for batch_data, batch_labels in tqdm(loader_train):
                batch_labels = batch_labels.to(self.device)

                optimizer.zero_grad()
                outputs = self(batch_data)
                loss = self.loss(outputs, batch_labels)
                loss.backward()
                optimizer.step()

                Total_loss+=loss.item()
            print(f'Total_loss: {Total_loss}')

    def Testing(self, loader_test, thold=0.5):
        probs_pred=[]
        probs_gt=[]
        self.eval()
        with torch.no_grad():
            for batch_data, batch_labels in tqdm(loader_test):
                logits=self(batch_data)
                probs=torch.softmax(logits,dim=-1)[:,1]
                probs_pred.append(probs.cpu())
                probs_gt.append(batch_labels.cpu())
            probs_pred = torch.cat(probs_pred)
            probs_gt = torch.cat(probs_gt)

        return cal_metri(probs_gt, probs_pred, thold)


class SelfAttention(nn.Module):
    def __init__(self, embed_dim):
        super(SelfAttention, self).__init__()
        self.query = nn.Linear(embed_dim, embed_dim, bias=False)
        self.key = nn.Linear(embed_dim, embed_dim, bias=False)
        self.value = nn.Linear(embed_dim, embed_dim, bias=False)
        self.dk = torch.sqrt(torch.tensor(embed_dim))
        
    def forward(self, x, masks):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        attn_weights = torch.matmul(q, k.transpose(1, 2))/self.dk
        
        attn_weights = F.softmax(attn_weights.masked_fill(masks.unsqueeze(1) == 0, -1e9),dim=-1).masked_fill(masks.unsqueeze(-1) == 0, 0)
        
        attended_values = torch.matmul(attn_weights, v)
        return F.relu(attended_values.mean(dim = 1))
    
class Multi_Self_Attention(nn.Module):
    def __init__(
            self,
            unit_len, 
            embedding_dim, 
            hidden_dim, 
            Dataset_,
            Dict,
            device,
            ):
        super(Multi_Self_Attention, self).__init__()
        
        self.Dataset=Dataset_
        self.Dict=Dict
        self.device=device

        # 定义损失函数
        self.loss=nn.BCELoss()
        
        '''
        以上对象为通用模块，必须被包含！
        Dict为字典，用作在Test中的分词
        '''

        self.embedding = nn.Embedding(Dict.length, embedding_dim, padding_idx=0)
        self.attention_units = nn.ModuleList([SelfAttention(embedding_dim) for i in range(unit_len)])
        
        self.fc = nn.Sequential(nn.Linear(unit_len * embedding_dim, hidden_dim),
                                nn.ReLU(),
                                nn.Linear(hidden_dim, hidden_dim),
                                nn.ReLU(),
                                nn.Linear(hidden_dim, 1),
                                nn.Sigmoid())

    def forward(self, x, masks):
        embedded = self.embedding(x)
        output = torch.cat([attention(embedded, masks) for attention in self.attention_units],dim=1)
        output = self.fc(output)
        return output[:, 0]

    def Training(self, loader_train, optimizer, epoches):
        # 训练模型
        self.train()
        for epoch in range(epoches):
            Total_loss=0
            for batch_data, batch_labels, _, batch_masks in tqdm(loader_train):
                batch_data = batch_data.to(self.device)
                batch_labels = batch_labels.to(self.device)
                batch_masks = batch_masks.to(self.device) 
                
                optimizer.zero_grad()
                outputs = self(batch_data,batch_masks)
                loss = self.loss(outputs, batch_labels.float())
                loss.backward()
                optimizer.step()

                Total_loss+=loss.item()
            print(f'Total_loss: {Total_loss}')

    def Testing(self, loader_test, thold=0.5):
        probs_pred=[]
        probs_gt=[]
        self.eval()
        with torch.no_grad():
            for batch_data, batch_labels in tqdm(loader_test):
                batch_token_texts = get_tokenization_texts(batch_data)

                batch_texts_as_numbers = self.Dict.tokenization(batch_token_texts)

                batch_texts_as_numbers = [i if i else [21] for i in batch_texts_as_numbers]

                batch_texts_as_numbers,_,batch_masks = padding_intercept(
                    batch_texts_as_numbers, 
                    std_len = 300, 
                    res_length = False, 
                    res_masks = True,
                    disable_tqdm=True
                    )

                batch_texts_as_numbers = torch.tensor(batch_texts_as_numbers).to(self.device)
                batch_masks = torch.tensor(batch_masks).to(self.device)

                probs=self(batch_texts_as_numbers, batch_masks)

                probs_pred.append(probs.cpu())
                probs_gt.append(batch_labels.cpu())
            probs_pred = torch.cat(probs_pred)
            probs_gt = torch.cat(probs_gt)

        return cal_metri(probs_gt, probs_pred, thold)

class Bi_LSTMModel(nn.Module):
    def __init__(
            self,
            embedding_dim, 
            hidden_dim, 
            num_layers,
            Dataset_,
            Dict,
            device,
            ):
        super(Bi_LSTMModel, self).__init__()
        
        self.Dataset=Dataset_
        self.Dict=Dict
        self.device=device

        # 定义损失函数
        self.loss=nn.BCELoss()
        
        '''
        以上对象为通用模块，必须被包含！
        Dict为字典，用作在Test中的分词
        '''

        self.embedding = nn.Embedding(Dict.length, embedding_dim, padding_idx=0)
        
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True, bidirectional=True)
        
        self.fc = nn.Sequential(nn.Linear(hidden_dim*2, hidden_dim),
                                nn.ReLU(),
                                nn.Linear(hidden_dim, hidden_dim),
                                nn.ReLU(),
                                nn.Linear(hidden_dim, 1),
                                nn.Sigmoid()
                               )
        
    def forward(self, x, lengths):
        embedded = self.embedding(x)
        packed_embedded = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_output, (hidden, cell) = self.lstm(packed_embedded)
        output, _ = pad_packed_sequence(packed_output, batch_first=True)
        
        # 创建索引张量，以便从每个序列中选择最后一个元素
        indices = (lengths - 1).unsqueeze(1).expand(lengths.size(0), output.size(2)).unsqueeze(1)
        # 使用gather函数从output张量中收集最后一个元素
        output2 = output.gather(1, indices).squeeze(1)
        
        output3 = self.fc(output2)
        return output3[:,0]

    def Training(self, loader_train, optimizer, epoches):
        # 训练模型
        self.train()
        for epoch in range(epoches):
            Total_loss=0
            for batch_data, batch_labels, batch_lengths, _ in tqdm(loader_train):
                batch_data = batch_data.to(self.device)
                batch_labels = batch_labels.to(self.device)
                batch_lengths = batch_lengths.to(self.device) 

                optimizer.zero_grad()
                outputs = self(batch_data, batch_lengths)
                loss = self.loss(outputs, batch_labels.float())
                loss.backward()
                optimizer.step()

                Total_loss+=loss.item()
            print(f'Total_loss: {Total_loss}')

    def Testing(self, loader_test, thold=0.5):
        probs_pred=[]
        probs_gt=[]
        self.eval()
        with torch.no_grad():
            for batch_data, batch_labels in tqdm(loader_test):
                batch_token_texts = get_tokenization_texts(batch_data, disable_tqdm=True)

                batch_texts_as_numbers = self.Dict.tokenization(batch_token_texts, disable_tqdm=True)

                batch_texts_as_numbers = [i if i else [21] for i in batch_texts_as_numbers]

                batch_texts_as_numbers,batch_lengths,_ = padding_intercept(
                    batch_texts_as_numbers, 
                    std_len = 300, 
                    res_length = True, 
                    res_masks = False,
                    disable_tqdm=True
                    )

                batch_texts_as_numbers = torch.tensor(batch_texts_as_numbers).to(self.device)
                batch_lengths = torch.tensor(batch_lengths).to(self.device)

                probs=self(batch_texts_as_numbers, batch_lengths)

                probs_pred.append(probs.cpu())
                probs_gt.append(batch_labels.cpu())
            probs_pred = torch.cat(probs_pred)
            probs_gt = torch.cat(probs_gt)

        return cal_metri(probs_gt, probs_pred, thold)
    
# 预训练模型
class BertClassifier(nn.Module):
    def __init__(
            self,
            EncoderPath,
            weights,
            Dataset_,
            Dict,
            device
            ):
        super(BertClassifier, self).__init__()
        
        self.Dataset=Dataset_
        self.Dict=Dict
        self.device=device

        # 定义损失函数
        weights=torch.tensor(weights).to(device)
        self.loss=nn.CrossEntropyLoss(weight=weights)
        
        '''
        以上对象为通用模块
        Dict为字典，用作在Test中的分词
        '''

        self.tokenizer = BertTokenizer.from_pretrained(EncoderPath, max_length=512,model_max_length=512)
        model = BertForSequenceClassification.from_pretrained(EncoderPath).to(device)

        for param in model.parameters():
            param.requires_grad = False
        for param in model.classifier.parameters():
            param.requires_grad = True
        for param in model.bert.pooler.parameters():
            param.requires_grad = True
        for param in model.bert.encoder.layer[-1].parameters():
            param.requires_grad = True

        self.model=model

    def forward(self, batch_data):
        train_encodings_other = self.tokenizer(batch_data, truncation=True, padding=True, return_tensors='pt')
        input_ids_other = train_encodings_other['input_ids'].to(self.device)
        attention_mask_other = train_encodings_other['attention_mask'].to(self.device)
        logits = self.model(input_ids = input_ids_other, attention_mask = attention_mask_other).logits
        return logits

    def Training(self, loader_train, optimizer, epoches):
        # 训练模型
        self.train()
        for epoch in range(epoches):
            Total_loss=0
            for batch_data,batch_labels in tqdm(loader_train):
                batch_labels = batch_labels.to(self.device)
                
                optimizer.zero_grad()

                logits=self(batch_data)
                loss = self.loss(logits, batch_labels)
                
                loss.backward()
                optimizer.step()

                Total_loss+=loss.item()
            print(f'Total_loss: {Total_loss}')

    def Testing(self, loader_test, thold=0.5):
        probs_pred=[]
        probs_gt=[]
        self.eval()
        with torch.no_grad():
            for batch_data, batch_labels in tqdm(loader_test):
                logits=self(batch_data)
                probs=torch.softmax(logits,dim=-1)[:,1]
                probs_pred.append(probs.cpu())
                probs_gt.append(batch_labels.cpu())
            probs_pred = torch.cat(probs_pred)
            probs_gt = torch.cat(probs_gt)
        return cal_metri(probs_gt, probs_pred, thold)

# 机器学习词袋模型
class RandomForest(nn.Module):
    def __init__(
            self,
            Path_AI_Ketwords,
            n_estimators, 
            n_jobs,
            seed,
            Dataset_,
            Dict,
            device
            ):
        super(RandomForest, self).__init__()
        
        self.Dataset=Dataset_
        self.Dict=Dict
        self.device=device

        self.dic_AI_word=get_dic_AI_word(Path_AI_Ketwords)

        self.rf_model = RandomForestClassifier(n_estimators= n_estimators, n_jobs = n_jobs, random_state=seed)
    def Training(self,tmp1, tmp2, tmp3):
        self.rf_model.fit(self.Dataset.data,self.Dataset.labels)

    def Testing(self, loader_test, thold=0.5):
        probs_pred=[]
        probs_gt=[]
        for batch_data, batch_labels in tqdm(loader_test):
            texts_af_spli = [textblob_tokenizer(text) for text in batch_data]
            texts_of_number = [get_AI_word_bag(text, self.dic_AI_word) for text in texts_af_spli]
            
            probs=self.rf_model.predict_proba(texts_of_number)
            probs_pred.append(torch.tensor(probs).cpu()[:,1])
            probs_gt.append(batch_labels.cpu())

        probs_pred = torch.cat(probs_pred)
        probs_gt = torch.cat(probs_gt)
        return cal_metri(probs_gt, probs_pred, thold)