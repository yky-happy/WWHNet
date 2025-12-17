import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import argparse
from distutils.util import strtobool
from train import main_LSConv_training

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='WWHNet')

    # =============== Basic Training Parameters ===============
    parser.add_argument('--train', type=strtobool, default=True,
                       help='Whether to train')
    parser.add_argument('--save_model', type=strtobool, default=True,
                       help='Whether to save the trained model')
    parser.add_argument('--pre_trained', type=strtobool, default=False,
                       help='Whether to use pre-trained model')
    parser.add_argument('--pre_trained_model_path', type=str, default="",
                       help='Pre-trained model weight path')

    # =============== Dataset and Experiment Configuration ===============
    parser.add_argument('--main_path', type=str, default="./dataset/CASME2_5_class_LOSO",
                       help='Dataset directory path')
    parser.add_argument('--exp_name', type=str, default="WWHNet",
                       help='Experiment results save folder name')

    # =============== Training Hyperparameters ===============
    parser.add_argument('--learning_rate', type=float, default=0.0001,
                       help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size')
    parser.add_argument('--seed', type=int, default=1337,
                       help='Random seed')
    parser.add_argument('--max_iter', type=int, default=20000,
                       help='Maximum iterations')

    # =============== Model Configuration ===============
    parser.add_argument('--model', type=str, default="WWHNet",
                       help='Model name (L branch uses standard structure)')
    parser.add_argument('--class_num', type=int, default=5,
                       help='Number of classification categories')

    # =============== Modified Model Specific Parameters ===============
    parser.add_argument('--input_size', type=int, default=64,
                       help='Input image size')


    # =============== Loss Function Configuration ===============
    parser.add_argument('--loss_function', type=str, default="FocalLoss_weighted",
                       choices=['CELoss', 'FocalLoss', 'FocalLoss_weighted'],
                       help='Loss function type')

    config = parser.parse_args()


    # Start training

    main_LSConv_training(config)