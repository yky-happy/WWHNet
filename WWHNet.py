import torch
import torch.nn as nn
import torch.nn.functional as F
from thop import profile, clever_format
import time
import numpy as np




class FEB(nn.Module):
   
    def __init__(self, input_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        return x

class PCRB(nn.Module):
  
    def __init__(self, in_channels=64, out_channels=64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        
        
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        residual = self.shortcut(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += residual
        out = self.relu2(out)
        
        return out


class CoordAtt(nn.Module):

    def __init__(self, inp, oup, reduction=32):
        super(CoordAtt, self).__init__()
        self.inp = inp
        self.oup = oup
        

        mip = max(8, inp // reduction)
        
         
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.ReLU(inplace=True)
        

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))  
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))  
        
         
        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0, bias=False)
    
    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        
       
        x_h = self.pool_h(x)  
        x_w = self.pool_w(x).permute(0, 1, 3, 2)  
        
     
        y = torch.cat([x_h, x_w], dim=2) 
        
   
        y = self.conv1(y)  
        y = self.bn1(y)
        y = self.act(y)
        
      
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)  
        
  
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()  
        
       
        out = identity * a_h * a_w  
        
        return out



class LightweightModalFusion(nn.Module):

    def __init__(self, feat_dim=512, enable_enhancement=True):
        super().__init__()
        self.feat_dim = feat_dim
        self.enable_enhancement = enable_enhancement
     
        
       
        self.attention_fc = nn.Sequential(
            nn.Linear(feat_dim * 3, feat_dim // 4),  
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim // 4, 3),  
            nn.Softmax(dim=1) 
        )
        
        
        if enable_enhancement:
            self.enhancement = nn.Sequential(
                nn.Linear(feat_dim * 3, feat_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2)
            )
        
         
        self.output_proj = nn.Linear(feat_dim, feat_dim)
        self.layer_norm = nn.LayerNorm(feat_dim)
        
    def forward(self, f_s, f_l, f_t):
        
        all_feats = torch.cat([f_s, f_l, f_t], dim=1)  
        
        
        modal_weights = self.attention_fc(all_feats) 
        
        
        fused_feat = (modal_weights[:, 0:1] * f_s + 
                      modal_weights[:, 1:2] * f_l + 
                      modal_weights[:, 2:3] * f_t)  
        
        
        if self.enable_enhancement:
            enhanced_feat = self.enhancement(all_feats) 
            fused_feat = fused_feat + enhanced_feat  
        
        
        fused_feat = self.output_proj(fused_feat)
        fused_feat = self.layer_norm(fused_feat)
        
        return fused_feat, modal_weights



class EnhancedAdaptiveDilatedConvBlock_CoordAtt(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1, feature_size=None, coord_reduction=32):
        super().__init__()
        
         
        if feature_size is None or feature_size >= 14:
            dilation = 2
           
        elif feature_size >= 7:
            dilation = 2
        
        else:
            dilation = 1
          
              
        
     
        branch_channels = out_channels // 2
        
   
        self.standard_conv1 = nn.Conv2d(in_channels, branch_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.standard_bn1 = nn.BatchNorm2d(branch_channels)
        self.standard_conv2 = nn.Conv2d(branch_channels, branch_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.standard_bn2 = nn.BatchNorm2d(branch_channels)
        
     
        self.dilated_conv1 = nn.Conv2d(in_channels, branch_channels, kernel_size=3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.dilated_bn1 = nn.BatchNorm2d(branch_channels)
        self.dilated_conv2 = nn.Conv2d(branch_channels, branch_channels, kernel_size=3, stride=1, padding=dilation, dilation=dilation, bias=False)
        self.dilated_bn2 = nn.BatchNorm2d(branch_channels)
        
 
        self.fusion_conv = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.fusion_bn = nn.BatchNorm2d(out_channels)
        

        self.coord_att = CoordAtt(out_channels, out_channels, reduction=coord_reduction)
        

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        
        self.relu = nn.ReLU(inplace=True)
        self.dilation = dilation
        
    def forward(self, x):
        identity = self.shortcut(x)
        
        
        standard_out = self.standard_conv1(x)
        standard_out = self.standard_bn1(standard_out)
        standard_out = self.relu(standard_out)
        standard_out = self.standard_conv2(standard_out)
        standard_out = self.standard_bn2(standard_out)
        
     
        dilated_out = self.dilated_conv1(x)
        dilated_out = self.dilated_bn1(dilated_out)
        dilated_out = self.relu(dilated_out)
        dilated_out = self.dilated_conv2(dilated_out)
        dilated_out = self.dilated_bn2(dilated_out)
        
        
        combined_out = torch.cat([standard_out, dilated_out], dim=1) 
        
      
        
        
        out = self.coord_att(combined_out)  # 
        out = out + identity  # 
        
        
        out = self.relu(out)
        
        return out

class Enhanced_Simplified_LRNet_T_CoordAtt(nn.Module):

    def __init__(self, input_channels=2, input_size=112, coord_reduction=32):
        super().__init__()
      
        
        
        self.stage_sizes = self._calculate_feature_sizes(input_size)
        print(f"  📏 : {self.stage_sizes}")
        
       
        self.feb = FEB(input_channels)
    
        
        
        self.pcrb = PCRB(64, 64)
        
    
        self.dilated_conv_block1 = EnhancedAdaptiveDilatedConvBlock_CoordAtt(
            64, 128, stride=2, feature_size=self.stage_sizes[0], coord_reduction=coord_reduction)
        self.dilated_conv_block2 = EnhancedAdaptiveDilatedConvBlock_CoordAtt(
            128, 256, stride=2, feature_size=self.stage_sizes[1], coord_reduction=coord_reduction)
        self.dilated_conv_block3 = EnhancedAdaptiveDilatedConvBlock_CoordAtt(
            256, 512, stride=2, feature_size=self.stage_sizes[2], coord_reduction=coord_reduction)
        
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
    def _calculate_feature_sizes(self, input_size):
      
        feb_output = input_size // 4  
        stage1_input = feb_output    
        stage2_input = stage1_input // 2  
        stage3_input = stage2_input // 2  
        return [stage1_input, stage2_input, stage3_input]
        
    def forward(self, x):
        x = self.feb(x)                   
        x = self.pcrb(x)                  
        x = self.dilated_conv_block1(x)   
        x = self.dilated_conv_block2(x)   
        x = self.dilated_conv_block3(x)  
        x = self.avgpool(x)               
        x = torch.flatten(x, 1)       
        return x


class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        residual = self.shortcut(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += residual
        out = self.relu2(out)
        
        return out

class Standard_LRNet(nn.Module):
  
    def __init__(self, input_channels):
        super().__init__()
       
        self.feb = FEB(input_channels)
        
       
        self.pcrb = PCRB(64, 64)
        
        
        self.conv_block1 = ConvBlock(64, 128, stride=2) 
        self.conv_block2 = ConvBlock(128, 256, stride=2) 
        self.conv_block3 = ConvBlock(256, 512, stride=2) 
        
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
    def forward(self, x):
        x = self.feb(x)  
        x = self.pcrb(x) 
        x = self.conv_block1(x)  
        x = self.conv_block2(x) 
        x = self.conv_block3(x)  
        x = self.avgpool(x) 
        x = torch.flatten(x, 1) 
        return x



class AUAM(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        
      
        self.au_relation_conv = nn.Conv2d(channels, channels*2, kernel_size=1)
        self.au_relation_bn = nn.BatchNorm2d(channels*2)
        
       
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels*2, max(1, channels//2), kernel_size=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(max(1, channels//2), channels*2, kernel_size=1),
            nn.Sigmoid()
        )
        
    
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(channels*2, max(1, channels//2), kernel_size=7, padding=3),
            nn.BatchNorm2d(max(1, channels//2)),
            nn.ReLU(inplace=False),
            nn.Conv2d(max(1, channels//2), 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
        
 
        self.au_importance = nn.Parameter(torch.ones(channels))
        
        
        self.enhance_conv = nn.Conv2d(channels*2, channels, kernel_size=3, padding=1)
        self.enhance_bn = nn.BatchNorm2d(channels)
        
    def forward(self, x):
        identity = x
        B, C, H, W = x.shape
        
 
        au_feat = F.relu(self.au_relation_bn(self.au_relation_conv(x)))  
        

        ch_att = self.channel_attention(au_feat)
        au_enhanced = au_feat * ch_att
        
        
        sp_att = self.spatial_attention(au_enhanced)  
        au_enhanced = au_enhanced * sp_att
        
        
        output = F.relu(self.enhance_bn(self.enhance_conv(au_enhanced)))  
        

        au_weights = self.au_importance.view(1, C, 1, 1).expand(B, C, H, W)
        output = output * au_weights + identity
        
        return output

class AUAM_ResidualBlock(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                              stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=False)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, 
                              stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
  
        self.auam = AUAM(out_channels)
        
 
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        
        self.relu2 = nn.ReLU(inplace=False)
    
    def forward(self, x):
        identity = x
        
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        

        out = self.auam(out)
        
        
        out = out + identity
        out = self.relu2(out)
        
        return out

class Enhanced_AUAM_LRNet(nn.Module):
    
    def __init__(self, input_channels=9):
        super().__init__()
        self.feb = FEB(input_channels) 
        self.pcrb = PCRB(64, 64)       
        
        self.stage1 = AUAM_ResidualBlock(64, 128, stride=2)   
        self.stage2 = AUAM_ResidualBlock(128, 256, stride=2)  
        self.stage3 = AUAM_ResidualBlock(256, 512, stride=2)  
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
    def forward(self, x):
        x = self.feb(x)      
        x = self.pcrb(x)     
        x = self.stage1(x)  
        x = self.stage2(x)   
        x = self.stage3(x)   
        x = self.avgpool(x)  
        x = x.view(x.size(0), -1)  
        return x



class WWHNet(nn.Module):
 
    def __init__(self, out_channels=5, input_size=112, enable_enhancement=True, coord_reduction=32):
        super().__init__()
         
        
        self.backbone_S = Standard_LRNet(input_channels=1)                        
        self.backbone_L = Enhanced_AUAM_LRNet(input_channels=9)                 
        self.backbone_T = Enhanced_Simplified_LRNet_T_CoordAtt(                 
            input_channels=2, input_size=input_size, coord_reduction=coord_reduction)
        
        
        self.fusion_module = LightweightModalFusion(feat_dim=512, enable_enhancement=enable_enhancement)
    
        
        
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(512, out_channels)
        
        
        self.last_modal_weights = None
    
    def forward(self, input):
 
        x_s = input[:, 0:1]     
        x_l = input[:, 1:10]    
        x_t = input[:, 10:12]  
        
        
        f_s = self.backbone_S(x_s)  
        f_l = self.backbone_L(x_l)  
        f_t = self.backbone_T(x_t)  
        
        
        fused_features, modal_weights = self.fusion_module(f_s, f_l, f_t)
        self.last_modal_weights = modal_weights
        
        
        features = self.dropout(fused_features) 
        output = self.classifier(features)       
        
        return output, fused_features
    
    def get_modal_weights(self):

        return self.last_modal_weights



def get_model(class_num=5, input_size=112, enable_enhancement=True, coord_reduction=32):

    return WWHNet(
        out_channels=class_num, 
        input_size=input_size, 
        enable_enhancement=enable_enhancement,
        coord_reduction=coord_reduction
    )


    