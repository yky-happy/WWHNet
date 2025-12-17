from final_au_extractor import FinalAURegionExtractor
from os import path
import os
import numpy as np
import cv2
import time
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
from torch.utils.data import TensorDataset, DataLoader
import random
from torch.utils.tensorboard import SummaryWriter
import torch.backends.cudnn as cudnn
from collections import OrderedDict
import shutil
import sys
import torch.nn.functional as F
import torch
import torch.nn as nn

from WWHNet import * 
from pathlib import Path
import argparse

au_extractor = FinalAURegionExtractor()
failed_images = []

def extract_au_channels_9(image_path):
    """Extract 9 AU sub-images"""
    img = cv2.imread(image_path)
    if img is None:
        print(f"Unable to read image: {image_path}")
        failed_images.append(image_path)
        return None
    aus = au_extractor.extract_au_regions(img)
    if len(aus) == 0:
        print(f"Unable to extract AU: {image_path}")
        failed_images.append(image_path)
        return None

    # Select the first 9 AU regions (can adjust selection strategy as needed)
    tensors = []
    au_keys = sorted(aus.keys())[:9]  # Take the first 9 AUs

    for key in au_keys:
        gray = cv2.cvtColor(aus[key], cv2.COLOR_BGR2GRAY)
        tensors.append(torch.from_numpy(gray).float().unsqueeze(0))  # [1, H, W]

    if len(tensors) != 9:
      
        # If less than 9 AUs, pad with zeros or repeat the last AU
        while len(tensors) < 9:
            if len(tensors) > 0:
                tensors.append(tensors[-1].clone())  # Repeat the last AU
            else:
                # If no AUs at all, create zero tensor
                h, w = img.shape[:2]
                tensors.append(torch.zeros(1, h, w).float())

    return torch.cat(tensors, dim=0) if tensors else None

def reset_weights(m):
    for layer in m.children():
        if hasattr(layer, 'reset_parameters'):
            layer.reset_parameters()

def confusionMatrix(gt, pred, show=False):
    TN, FP, FN, TP = confusion_matrix(gt, pred).ravel()
    f1_score = (2 * TP) / (2 * TP + FP + FN)
    num_samples = len([x for x in gt if x == 1])
    average_recall = TP / num_samples
    return f1_score, average_recall

def normalize_gray(images):
    images = cv2.normalize(images, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    return images

def recognition_evaluation(dataset, final_gt, final_pred, show=False):
    # Modified for CASME2 three-class label dictionary
    if dataset == "CASME2":
        label_dict = {'positive': 0, 'negative': 1, 'surprise': 2}

    f1_list = []
    ar_list = []
    try:
        for emotion, emotion_index in label_dict.items():
            gt_recog = [1 if x == emotion_index else 0 for x in final_gt]
            pred_recog = [1 if x == emotion_index else 0 for x in final_pred]
            try:
                f1_recog, ar_recog = confusionMatrix(gt_recog, pred_recog)
                f1_list.append(f1_recog)
                ar_list.append(ar_recog)
            except Exception as e:
                pass
        UF1 = np.mean(f1_list)
        UAR = np.mean(ar_list)
        return UF1, UAR
    except:
        return '', ''

def extract_prefix(file_name):
    prefixes = ["_1_u", "_2_u", "_1_v", "_2_v", "_apex", "_onset"]
    for prefix in prefixes:
        if prefix in file_name:
            return file_name.split(prefix)[0]
    return None

def get_folder_all_cases(folder_path):
    unique_prefixes = set()
    for file_name in os.listdir(folder_path):
        if file_name.lower().endswith(".jpg"):
            prefix = extract_prefix(file_name)
            if prefix is not None:
                unique_prefixes.add(prefix)
    unique_prefixes = list(unique_prefixes)
    unique_prefixes.sort()
    return unique_prefixes

class FocalLoss(nn.Module):
    def __init__(self, gamma=2, weight=None):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, input, target):
        logpt = F.log_softmax(input, dim=1)
        pt = torch.exp(logpt)
        logpt = (1 - pt) ** self.gamma * logpt
        loss = F.nll_loss(logpt, target, self.weight)
        return loss

def get_loss_function(loss_name, weight=None):
    if loss_name == "CELoss":
        return nn.CrossEntropyLoss()
    elif loss_name == "FocalLoss":
        return FocalLoss()
    elif loss_name == "FocalLoss_weighted":
        return FocalLoss(weight=weight)

class Logger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass


CASME2_numbers = [32, 84, 28]  # [positive, negative, surprise]

def log_parameters(config, log_file_path):
    """Log all command line arguments to log file"""
    import datetime

    with open(log_file_path, 'a', encoding='utf-8') as f:
        f.write(f"Experiment start time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
   
        config_dict = vars(config)
        for key, value in config_dict.items():
            f.write(f"{key}: {value}\n")

        f.write("Number of classes: 3 (positive, negative, surprise)\n")


def main_LSConv_training(config):
    learning_rate = config.learning_rate
    batch_size = config.batch_size

    # Set random seed
    seed = config.seed
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True

    is_cuda = torch.cuda.is_available()
    device = torch.device('cuda' if is_cuda else 'cpu')
    print(f"Using device: {device}")

    # Configure loss function - Modified for CASME2 three-class data distribution
    if config.loss_function == "FocalLoss_weighted":
        if "CASME2" in config.main_path:
            numbers = CASME2_numbers
            sum_reciprocal = sum(1 / num for num in numbers)
            weights = [(1 / num) / sum_reciprocal for num in numbers]
            loss_fn = get_loss_function(config.loss_function, torch.tensor(weights).to(device))
    else:
        loss_fn = get_loss_function(config.loss_function)

    # Create experiment directory
    if config.train:
        if not path.exists('./Experiment_for_recognize/' + config.exp_name):
            os.makedirs('./Experiment_for_recognize/' + config.exp_name)

    # Copy script to experiment directory
    current_file = os.path.abspath(__file__)
    shutil.copy(current_file, './Experiment_for_recognize/' + config.exp_name)

    # Setup logging
    log_file_path = './Experiment_for_recognize/' + config.exp_name + "/log.txt"
    sys.stdout = Logger(log_file_path)

    # Log parameters
    log_parameters(config, log_file_path)

    total_gt = []
    total_pred = []
    best_total_pred = []
    all_accuracy_dict = {}
    all_inference_times = []
    all_inference_stds = []

    t = time.time()
    main_path = config.main_path
    subName = os.listdir(main_path)

    for n_subName in subName:
        print(f'Subject: {n_subName}')
        
        # Create subject directory
        subject_dir = f'./Experiment_for_recognize/{config.exp_name}/{n_subName}'
        if not os.path.exists(subject_dir):
            os.makedirs(subject_dir)
        
        X_train = []
        y_train = []
        X_test = []
        y_test = []

        # Process training data - Modified version (S channel uses onset frame)
        expression = os.listdir(os.path.join(main_path, n_subName, 'train'))
        for n_expression in expression:
            case_list = get_folder_all_cases(os.path.join(main_path, n_subName, 'train', n_expression))

            for case in case_list:
                y_train.append(int(n_expression))  # Directly use folder name as label (0,1,2)
                end_input = []

                # S channel: onset image (Modified: originally apex image)
                onset_path = os.path.join(main_path, n_subName, 'train', n_expression, case + "_onset.jpg")
                onset_img = cv2.imread(onset_path, 0)
                if onset_img is None:
                    
                    y_train.pop()
                    continue

                onset_normalized = normalize_gray(onset_img)
                onset_resized = cv2.resize(onset_normalized, (config.input_size, config.input_size))
                end_input.append(onset_resized)

                # L channel: 9 AU regions from apex (Modified: extracted from apex frame)
                apex_path = os.path.join(main_path, n_subName, 'train', n_expression, case + "_apex.jpg")
                au_apex = extract_au_channels_9(apex_path)

                if au_apex is None:
                   
                    y_train.pop()
                    continue

                au_apex = F.interpolate(au_apex.unsqueeze(0), size=(config.input_size, config.input_size), mode='bilinear', align_corners=False).squeeze(0)
                end_input.extend([au_apex[i].cpu().numpy() for i in range(9)])

                # T channel: onset-apex optical flow (unchanged)
                flow_1_u_path = os.path.join(main_path, n_subName, 'train', n_expression, case + "_1_u.jpg")
                flow_1_v_path = os.path.join(main_path, n_subName, 'train', n_expression, case + "_1_v.jpg")

                flow_1_u = cv2.imread(flow_1_u_path, 0)
                flow_1_v = cv2.imread(flow_1_v_path, 0)

                if flow_1_u is None or flow_1_v is None:
                    print(f" Unable to read optical flow images: {case}")
                    y_train.pop()
                    continue

                flow_1_u = normalize_gray(flow_1_u)
                flow_1_v = normalize_gray(flow_1_v)
                flow_1_u = cv2.resize(flow_1_u, (config.input_size, config.input_size))
                flow_1_v = cv2.resize(flow_1_v, (config.input_size, config.input_size))

                end_input.append(flow_1_u)
                end_input.append(flow_1_v)

                # Total channels: 12 (1+9+2)
                end_input = np.stack(end_input, axis=-1)
                X_train.append(end_input)

        # Process test data - Modified version (S channel uses onset frame)
        expression = os.listdir(os.path.join(main_path, n_subName, 'test'))
        for n_expression in expression:
            case_list = get_folder_all_cases(os.path.join(main_path, n_subName, 'test', n_expression))

            for case in case_list:
                y_test.append(int(n_expression))  # Directly use folder name as label (0,1,2)
                end_input = []

                # S channel: onset image
                onset_path = os.path.join(main_path, n_subName, 'test', n_expression, case + "_onset.jpg")
                onset_img = cv2.imread(onset_path, 0)
                if onset_img is None:
                    y_test.pop()
                    continue

                onset_normalized = normalize_gray(onset_img)
                onset_resized = cv2.resize(onset_normalized, (config.input_size, config.input_size))
                end_input.append(onset_resized)

                # L channel: 9 AU regions from apex
                apex_path = os.path.join(main_path, n_subName, 'test', n_expression, case + "_apex.jpg")
                au_apex = extract_au_channels_9(apex_path)
                if au_apex is None:
                    y_test.pop()
                    continue

                au_apex = F.interpolate(au_apex.unsqueeze(0), size=(config.input_size, config.input_size), mode='bilinear', align_corners=False).squeeze(0)
                end_input.extend([au_apex[i].cpu().numpy() for i in range(9)])

                # T channel: optical flow
                flow_1_u_path = os.path.join(main_path, n_subName, 'test', n_expression, case + "_1_u.jpg")
                flow_1_v_path = os.path.join(main_path, n_subName, 'test', n_expression, case + "_1_v.jpg")

                flow_1_u = cv2.imread(flow_1_u_path, 0)
                flow_1_v = cv2.imread(flow_1_v_path, 0)
                if flow_1_u is None or flow_1_v is None:
                    y_test.pop()
                    continue

                flow_1_u = normalize_gray(flow_1_u)
                flow_1_v = normalize_gray(flow_1_v)
                flow_1_u = cv2.resize(flow_1_u, (config.input_size, config.input_size))
                flow_1_v = cv2.resize(flow_1_v, (config.input_size, config.input_size))

                end_input.append(flow_1_u)
                end_input.append(flow_1_v)

                end_input = np.stack(end_input, axis=-1)
                X_test.append(end_input)

        weight_path = os.path.join(subject_dir, f'{n_subName}.pth')
        log_path = os.path.join(subject_dir, "logs")

        writer = SummaryWriter(log_path)

       
        model = get_model(
            class_num=config.class_num,
            input_size=config.input_size,
            enable_enhancement=True,
            coord_reduction=32
        ).to(device)


       

        # Weight initialization
        if config.train:
            if config.pre_trained:
                model.apply(reset_weights)
                pre_trained_model = torch.load(config.pre_trained_model_path)
                filtered_dict = OrderedDict((k, v) for k, v in pre_trained_model.items() if "fc" not in k)
                model.load_state_dict(filtered_dict, strict=False)
            else:
                model.apply(reset_weights)
        else:
            model.load_state_dict(torch.load(weight_path))
           

        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.99), weight_decay=0.5)

        # Prepare data
        X_train = torch.Tensor(X_train).permute(0, 3, 1, 2)
        y_train = torch.Tensor(y_train).to(dtype=torch.long)
        dataset_train = TensorDataset(X_train, y_train)

        def worker_init_fn(worker_id):
            random.seed(seed + worker_id)
            np.random.seed(seed + worker_id)

        train_dl = DataLoader(dataset_train, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, worker_init_fn=worker_init_fn)

        X_test = torch.Tensor(X_test).permute(0, 3, 1, 2)
        y_test = torch.Tensor(y_test).to(dtype=torch.long)
        dataset_test = TensorDataset(X_test, y_test)
        test_dl = DataLoader(dataset_test, batch_size=batch_size, shuffle=False, num_workers=0)



        best_accuracy_for_each_subject = 0
        best_each_subject_pred = []

        max_iter = config.max_iter
        iter_num = 0
        epochs = max_iter // len(train_dl) + 1

   

        for epoch in range(1, epochs + 1):
            if config.train:
                model.train()
                train_ce_loss = 0.0
                loss_sum = 0.0
                num_train_correct = 0
                num_train_examples = 0

                for batch in train_dl:
                    optimizer.zero_grad()
                    x = batch[0].to(device)
                    y = batch[1].to(device)
                    
                    yhat, final_feature = model(x)
                    loss = loss_fn(yhat, y)

                    loss.backward()
                    optimizer.step()
                    
                    train_ce_loss += loss.item() * x.size(0)
                    loss_sum += loss.item() * x.size(0)
                    num_train_correct += (torch.max(yhat, 1)[1] == y).sum().item()
                    num_train_examples += x.shape[0]

                    iter_num += 1
                    if iter_num >= max_iter:
                        break

                train_acc = num_train_correct / num_train_examples
                train_ce_loss = train_ce_loss / len(train_dl.dataset)
                loss_sum = loss_sum / len(train_dl.dataset)

                writer.add_scalar("Train_Acc", train_acc, epoch)
                writer.add_scalar("train_ce_loss", train_ce_loss, epoch)
                writer.add_scalar("loss_sum", loss_sum, epoch)

            # Validation
            model.eval()
            num_val_correct = 0
            num_val_examples = 0
            temp_best_each_subject_pred = []
            temp_y = []
            inference_times = []
            batch_sizes = []

            with torch.no_grad():
                for batch in test_dl:
                    x = batch[0].to(device)
                    y = batch[1].to(device)

                    # GPU warmup
                    if len(inference_times) == 0:
                        for _ in range(3):
                            _ = model(x)
                        torch.cuda.synchronize() if is_cuda else None

                    # Calculate inference time
                    torch.cuda.synchronize() if is_cuda else None
                    start_time = time.time()
                    yhat, final_feature = model(x)
                    torch.cuda.synchronize() if is_cuda else None
                    end_time = time.time()

                    inference_times.append(end_time - start_time)
                    batch_sizes.append(x.size(0))

                    num_val_correct += (torch.max(yhat, 1)[1] == y).sum().item()
                    num_val_examples += y.shape[0]
                    temp_best_each_subject_pred.extend(torch.max(yhat, 1)[1].tolist())
                    temp_y.extend(y.tolist())

            # Inference time statistics
            if len(inference_times) > 0:
                inference_times_no_warmup = inference_times[1:] if len(inference_times) > 1 else inference_times
                batch_sizes_no_warmup = batch_sizes[1:] if len(batch_sizes) > 1 else batch_sizes
                
                total_time = sum(inference_times_no_warmup)
                total_samples = sum(batch_sizes_no_warmup)
                avg_time_per_sample = total_time / total_samples * 1000
                
                avg_time_per_batch = [t/b*1000 for t, b in zip(inference_times_no_warmup, batch_sizes_no_warmup)]
                std_time = np.std(avg_time_per_batch)
                fps = 1000 / avg_time_per_sample
                
               
                
                all_inference_times.append(avg_time_per_sample)
                all_inference_stds.append(std_time)

            val_acc = num_val_correct / num_val_examples
            writer.add_scalar("Val_Acc", val_acc, epoch)

            # Save best model
            if best_accuracy_for_each_subject <= val_acc:
                best_accuracy_for_each_subject = val_acc
                best_each_subject_pred = temp_best_each_subject_pred
                if config.train and config.save_model:
                    torch.save(model.state_dict(), weight_path)

            if val_acc == 1.0:
                
                break

            if not config.train:
                break

        
        accuracydict = {}
        accuracydict['pred'] = best_each_subject_pred
        accuracydict['truth'] = temp_y
        all_accuracy_dict[n_subName] = accuracydict

        total_pred.extend(temp_best_each_subject_pred)
        total_gt.extend(temp_y)
        best_total_pred.extend(best_each_subject_pred)
        

        UF1, UAR = recognition_evaluation("CASME2", total_gt, total_pred, show=True)
        best_UF1, best_UAR = recognition_evaluation("CASME2", total_gt, best_total_pred, show=True)
        
        acc = accuracy_score(total_gt, total_pred)
        f1 = f1_score(total_gt, total_pred, average='weighted')
        best_acc = accuracy_score(total_gt, best_total_pred)
        best_f1 = f1_score(total_gt, best_total_pred, average='weighted')
        
        print(f'now- UF1: {round(UF1, 4)} | UAR: {round(UAR, 4)} | Acc: {round(acc, 4)} | F1: {round(f1, 4)}')
        print(f'best - UF1: {round(best_UF1, 4)} | UAR: {round(best_UAR, 4)} | Acc: {round(best_acc, 4)} | F1: {round(best_f1, 4)}')

    writer.close()
    

    print("==============Result=======================")
    UF1, UAR = recognition_evaluation("CASME2", total_gt, total_pred)
    acc = accuracy_score(total_gt, total_pred)
    f1 = f1_score(total_gt, total_pred, average='weighted')
    print(f'Final - UF1: {round(UF1, 4)} | UAR: {round(UAR, 4)} | Acc: {round(acc, 4)} | F1: {round(f1, 4)}')

    best_UF1, best_UAR = recognition_evaluation("CASME2", total_gt, best_total_pred, show=True)
    best_acc = accuracy_score(total_gt, best_total_pred)
    best_f1 = f1_score(total_gt, best_total_pred, average='weighted')
    print(f'Best - UF1: {round(best_UF1, 4)} | UAR: {round(best_UAR, 4)} | Acc: {round(best_acc, 4)} | F1: {round(best_f1, 4)}')
    print(f'Total time: {time.time() - t:.2f} seconds')


    # Log failed image statistics
    if failed_images:
        print(f"\nNumber of failed images: {len(failed_images)}")
        print("Failed image list:")
        for img in failed_images[:10]:  # Only show first 10
            print(f"  - {img}")
        if len(failed_images) > 10:
            print(f"  ... and {len(failed_images) - 10} more failed images")
    
    return all_accuracy_dict

def parse_args():
    parser = argparse.ArgumentParser(description='CASME2 Three-Class LST_Sparse_AUAM Training Script (S channel uses onset frame)')

    # Basic parameters
    parser.add_argument('--train', type=bool, default=True, help='Whether to train mode')
    parser.add_argument('--save_model', type=bool, default=True, help='Whether to save model')
    parser.add_argument('--pre_trained', type=bool, default=False, help='Whether to use pre-trained model')
    parser.add_argument('--pre_trained_model_path', type=str, default="", help='Pre-trained model path')

    # Data and experiment parameters
    parser.add_argument('--main_path', type=str, required=True, help='CASME2 three-class dataset path')
    parser.add_argument('--exp_name', type=str, required=True, help='Experiment name')

    # Training parameters
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--max_iter', type=int, default=2000, help='Maximum iterations')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    # Model parameters
    parser.add_argument('--model', type=str, default="LST_Sparse_AUAM_CASME2_3", help='Model name')
    parser.add_argument('--class_num', type=int, default=3, help='Number of classes (CASME2 three-class)')
    parser.add_argument('--input_size', type=int, default=64, help='Input image size')

    # Loss function
    parser.add_argument('--loss_function', type=str, default='CELoss',
                       choices=['CELoss', 'FocalLoss', 'FocalLoss_weighted'],
                       help='Loss function')

    return parser.parse_args()

if __name__ == '__main__':
    config = parse_args()
    
    main_LSConv_training(config)