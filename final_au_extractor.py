import cv2
import numpy as np
import os
import warnings
import torch
from facenet_pytorch import MTCNN
import dlib

class FinalAURegionExtractor:
    """
    修改后的AU区域提取器：
    - 去掉AU region #1的left和right
    - 用Left eyes和right eyes代替AU region #1的两个区域
    - 把AU region #5的下边界提高到下嘴唇位置
    - AU region #5的外边界与眼部区域外边界对齐
    - AU region #6的上边界与AU region 3下边界对齐，下边界和左右边界都扩大一丢丢
    - Left eye和right eye的内边界按对称轴分割，外边界进一步扩大
    - AU region #2的外边界进一步扩大，上边界缩小一丢丢
    
    新的9个区域：
    1. Left Eye (代替AU region #1 left) - 内边界按对称轴，外边界进一步扩大
    2. Right Eye (代替AU region #1 right) - 内边界按对称轴，外边界进一步扩大  
    3. AU region #2 (眉间) - 外边界进一步扩大，上边界缩小一丢丢
    4. AU region #3 left (左侧面部中部)
    5. AU region #3 right (右侧面部中部)
    6. AU region #4 (鼻子中央)
    7. AU region #5 left (左侧脸颊，外边界与left eye对齐)
    8. AU region #5 right (右侧脸颊，外边界与right eye对齐)
    9. AU region #6 (嘴部和下巴) - 上边界与AU region 3下边界对齐，下边界和左右边界都扩大一丢丢
    """

    def __init__(self, predictor_path: str = None):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        try:
            self.mtcnn = MTCNN(image_size=160, margin=0, min_face_size=20,
                                thresholds=[0.6, 0.7, 0.7], factor=0.709,
                                post_process=False, keep_all=True, device=device)
            print(f"✅ MTCNN加载成功 (设备: {device})")
        except Exception as e:
            print(f"⚠️ MTCNN加载失败: {e}")
            self.mtcnn = None
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        if predictor_path is None:
            possible_paths = [
                'shape_predictor_68_face_landmarks.dat',
                './shape_predictor_68_face_landmarks.dat',
                '../shape_predictor_68_face_landmarks.dat'
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    predictor_path = path
                    break
            if predictor_path is None:
                raise FileNotFoundError("shape_predictor_68_face_landmarks.dat 文件不存在")

        self.predictor = dlib.shape_predictor(predictor_path)

        # ===== 修改后的9个AU区域定义 =====
        self.au_definitions = {
            # Left Eye (代替原AU region #1 left)
            'au_region_left_eye': {
                'name': 'Left Eye Region', 
                'anchor_points': [36, 37, 38, 39, 40, 41],  # 左眼轮廓
                'size_ratio': (0.35, 0.28),  # 扩大区域
                'offset': (0.00, 0.00),
                'extend_to_axis': True  # 扩展到对称轴
            },
            
            # Right Eye (代替原AU region #1 right)
            'au_region_right_eye': {
                'name': 'Right Eye Region', 
                'anchor_points': [42, 43, 44, 45, 46, 47],  # 右眼轮廓
                'size_ratio': (0.35, 0.28),  # 扩大区域
                'offset': (0.00, 0.00),
                'extend_to_axis': True  # 扩展到对称轴
            },
            
            # AU region #2: 眉间区域 (整体) - 下边界往下扩展，外边界再次扩大，上边界缩小一丢丢
            'au_region_2': {
                'name': 'AU Region #2 (Glabella)', 
                'anchor_points': [19, 20, 21, 22, 23, 24],  # 眉毛中间部分
                'size_ratio': (0.43, 0.30),  # 再次扩大宽度（外边界）
                'offset': (0.00, 0.03)  # 向下偏移减少（从0.05减少到0.03，上边界缩小一丢丢）
            },
            
            # AU region #3: 对称区域 - 眼下鼻翼区域 (以对称轴分割)
            'au_region_3_left':  {
                'name': 'AU Region #3 Left (Lower Eyelid & Nasal)', 
                'anchor_points': [39, 40, 41, 31, 32],  # 仅用于兼容，实际使用对称计算
                'size_ratio': (0.25, 0.22),  # 宽度为面部的25%
                'offset': (0, 0),
                'symmetric': True  # 标记为对称区域
            },
            'au_region_3_right': {
                'name': 'AU Region #3 Right (Lower Eyelid & Nasal)', 
                'anchor_points': [42, 46, 47, 35, 34],  # 仅用于兼容，实际使用对称计算
                'size_ratio': (0.25, 0.22),  # 宽度为面部的25%
                'offset': (0, 0),
                'symmetric': True  # 标记为对称区域
            },
            
            # AU region #4: 鼻子中央区域 - 扩大左右边界
            'au_region_4': {
                'name': 'AU Region #4 (Nose Center)', 
                'anchor_points': [27, 28, 29, 30, 31, 32, 33, 34, 35],  # 鼻子区域
                'size_ratio': (0.42, 0.32),  # 扩大左右边界
                'offset': (0.00, 0.02)       
            },
            
            # AU region #5: 对称区域 - 嘴唇鼻子脸颊区域，下边界到下嘴唇，外边界扩大
            'au_region_5_left':  {
                'name': 'AU Region #5 Left (Mouth-Nose-Cheek)', 
                'anchor_points': [48, 49, 31, 3, 4],  # 仅用于兼容，实际使用对称计算
                'size_ratio': (0.32, 0.28),  # 扩大外边界（增加宽度）
                'offset': (0.02, 0),  # 向右调整
                'symmetric': True,  # 标记为对称区域
                'lower_lip_boundary': True  # 新增标记：下边界到下嘴唇
            },
            'au_region_5_right': {
                'name': 'AU Region #5 Right (Mouth-Nose-Cheek)', 
                'anchor_points': [54, 53, 35, 13, 14],  # 仅用于兼容，实际使用对称计算
                'size_ratio': (0.32, 0.28),  # 扩大外边界（增加宽度）
                'offset': (0.02, 0),  # 向右调整
                'symmetric': True,  # 标记为对称区域
                'lower_lip_boundary': True  # 新增标记：下边界到下嘴唇
            },
            
            # AU region #6: 嘴巴和下巴区域 - 上边界与AU region 3下边界对齐，下边界和左右边界都扩大一丢丢
            'au_region_6': {
                'name': 'AU Region #6 (Mouth & Chin)', 
                'anchor_points': [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 6, 7, 8, 9, 10],  # 嘴部和下巴
                'size_ratio': (0.42, 0.25),  # 左右边界进一步扩大（从0.40增加到0.42）
                'offset': (0.00, 0.18),  # 向上调整更多
                'adjust_lower_boundary': True,  # 标记需要特殊处理边界
                'align_with_au3': True  # 新增标记：上边界与AU region 3对齐
            }
        }

    def _detect_face_mtcnn(self, image):
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        boxes, _ = self.mtcnn.detect(rgb_image)
        if boxes is None or len(boxes) == 0:
            return None
        areas = [(box[2]-box[0])*(box[3]-box[1]) for box in boxes]
        x, y, x2, y2 = boxes[np.argmax(areas)].astype(int)
        return (x, y, x2-x, y2-y)

    def _detect_face_opencv(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        if len(faces) == 0:
            return None
        areas = [w*h for (x,y,w,h) in faces]
        return tuple(faces[np.argmax(areas)])

    def _get_face_landmarks(self, image):
        face_bbox = self._detect_face_mtcnn(image) if self.mtcnn else self._detect_face_opencv(image)
        if face_bbox is None:
            return None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        x, y, w, h = face_bbox
        rect = dlib.rectangle(x, y, x+w, y+h)
        shape = self.predictor(gray, rect)
        landmarks = np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)])
        return landmarks, face_bbox

    def _calculate_region_bbox(self, landmarks, face_bbox, region_info, img_shape):
        # 特殊处理对称区域
        if 'symmetric' in region_info and region_info['symmetric']:
            return self._calculate_symmetric_region_bbox(landmarks, face_bbox, region_info, img_shape)
        
        # 特殊处理眼部区域扩展到对称轴
        if 'extend_to_axis' in region_info and region_info['extend_to_axis']:
            return self._calculate_eye_region_bbox(landmarks, face_bbox, region_info, img_shape)
        
        # 特殊处理AU region 6的下边界调整
        if 'adjust_lower_boundary' in region_info and region_info['adjust_lower_boundary']:
            return self._calculate_au6_region_bbox(landmarks, face_bbox, region_info, img_shape)
        
        # 原有的计算方法
        anchor_points = landmarks[region_info['anchor_points']]
        center_x = np.mean(anchor_points[:,0])
        center_y = np.mean(anchor_points[:,1])
        face_x, face_y, face_w, face_h = face_bbox
        w_ratio, h_ratio = region_info['size_ratio']
        region_w = int(face_w * w_ratio)
        region_h = int(face_h * h_ratio)
        offset_x, offset_y = region_info['offset']
        center_x += face_w * offset_x
        center_y += face_h * offset_y
        x = int(center_x - region_w/2)
        y = int(center_y - region_h/2)
        img_h, img_w = img_shape
        x = max(0, min(x, img_w - region_w))
        y = max(0, min(y, img_h - region_h))
        region_w = min(region_w, img_w - x)
        region_h = min(region_h, img_h - y)
        return (x, y, region_w, region_h)
    
    def _calculate_au6_region_bbox(self, landmarks, face_bbox, region_info, img_shape):
        """计算AU region 6的边界框，上边界与AU region 3下边界对齐，下边界和左右边界都扩大一丢丢"""
        face_x, face_y, face_w, face_h = face_bbox
        
        # 获取嘴部和下巴的关键点
        mouth_points = landmarks[48:68]  # 嘴部轮廓点
        chin_points = landmarks[6:11]   # 下巴点
        
        # 确定上边界：与AU region 3的下边界对齐（鼻翼位置）
        nose_wing_y = np.mean([landmarks[31][1], landmarks[35][1]])  # 鼻翼高度，与AU region 3下边界一致
        adjusted_top = nose_wing_y
        
        # 确定下边界：下边界扩大一丢丢（进一步增加向下扩展的比例）
        chin_bottom = np.max(chin_points[:, 1])
        mouth_bottom = np.max(mouth_points[:, 1])
        
        # 下边界扩大一丢丢：进一步增加向下扩展的比例
        adjusted_bottom = mouth_bottom + (chin_bottom - mouth_bottom) * 0.80  # 下边界扩大一丢丢（从0.75增加到0.80）
        
        # 水平居中
        mouth_center_x = np.mean(mouth_points[:, 0])
        
        # 计算区域尺寸（左右边界已在size_ratio中调整为0.42）
        w_ratio, h_ratio = region_info['size_ratio']
        region_w = int(face_w * w_ratio)  # 左右边界已扩大
        region_h = int(adjusted_bottom - adjusted_top)  # 使用调整后的上下边界
        
        # 位置计算
        x = int(mouth_center_x - region_w/2)
        y = int(adjusted_top)  # 使用与AU region 3对齐的上边界
        
        # 边界检查
        img_h, img_w = img_shape
        x = max(0, min(x, img_w - region_w))
        y = max(0, min(y, img_h - region_h))
        region_w = min(region_w, img_w - x)
        region_h = min(region_h, img_h - y)
        
        return (x, y, region_w, region_h)
    
    def _calculate_eye_region_bbox(self, landmarks, face_bbox, region_info, img_shape):
        """计算眼部区域的边界框，内边界按对称轴分割，外边界进一步扩大"""
        face_x, face_y, face_w, face_h = face_bbox
        
        # 确定对称轴
        symmetry_axis_x = landmarks[30][0]
        
        # 获取眼部锚点
        anchor_points = landmarks[region_info['anchor_points']]
        center_x = np.mean(anchor_points[:,0])
        center_y = np.mean(anchor_points[:,1])
        
        # 获取区域配置
        region_name = region_info['name']
        w_ratio, h_ratio = region_info['size_ratio']
        region_h = int(face_h * h_ratio)
        
        # 根据左右眼确定区域边界，严格按对称轴分割内边界，进一步扩大外边界
        if 'Left' in region_name:
            # 左眼：右边界严格在对称轴，左边界（外边界）进一步扩大
            eye_left = np.min(anchor_points[:,0])
            x = int(eye_left - face_w * 0.10)  # 外边界进一步扩大（从0.08增加到0.10）
            region_w = int(symmetry_axis_x - x)  # 右边界严格在对称轴
        else:
            # 右眼：左边界严格在对称轴，右边界（外边界）进一步扩大
            eye_right = np.max(anchor_points[:,0])
            x = int(symmetry_axis_x)  # 左边界严格在对称轴
            region_w = int(eye_right + face_w * 0.10 - x)  # 外边界进一步扩大（从0.08增加到0.10）
        
        # 垂直居中
        y = int(center_y - region_h/2)
        
        # 边界检查
        img_h, img_w = img_shape
        x = max(0, min(x, img_w - region_w))
        y = max(0, min(y, img_h - region_h))
        region_w = min(region_w, img_w - x)
        region_h = min(region_h, img_h - y)
        
        return (x, y, region_w, region_h)
    
    def _calculate_symmetric_region_bbox(self, landmarks, face_bbox, region_info, img_shape):
        """计算对称区域的边界框"""
        face_x, face_y, face_w, face_h = face_bbox
        
        # 确定对称轴 - 使用鼻尖(30)的x坐标
        symmetry_axis_x = landmarks[30][0]
        
        # 获取区域配置
        region_name = region_info['name']
        w_ratio, h_ratio = region_info['size_ratio']
        region_w = int(face_w * w_ratio)
        region_h = int(face_h * h_ratio)
        
        if 'AU Region #3' in region_name:
            # AU Region 3: 眼下到鼻翼区域
            if 'Left' in region_name:
                # 左侧：从对称轴向左扩展
                x = int(symmetry_axis_x - region_w)
            else:
                # 右侧：从对称轴向右扩展
                x = int(symmetry_axis_x)
            
            # 垂直位置：眼下到鼻翼
            eye_y = np.mean([landmarks[36][1], landmarks[45][1]])  # 左右眼平均高度
            nose_wing_y = np.mean([landmarks[31][1], landmarks[35][1]])  # 鼻翼高度
            y = int(eye_y)
            region_h = int(nose_wing_y - eye_y)
            
        elif 'AU Region #5' in region_name:
            # AU Region 5: 修改下边界到下嘴唇位置，外边界与眼部区域对齐
            offset_x, offset_y = region_info['offset']
            
            # 获取眼部区域的外边界位置，确保与眼部外边界对齐
            if 'Left' in region_name:
                # 左侧：外边界与left eye的外边界保持一致
                left_eye_points = landmarks[36:42]  # 左眼轮廓点
                eye_left = np.min(left_eye_points[:,0])
                x = int(eye_left - face_w * 0.10)  # 与left eye外边界一致
                region_w = int(symmetry_axis_x - x)  # 右边界到对称轴
            else:
                # 右侧：外边界与right eye的外边界保持一致
                right_eye_points = landmarks[42:48]  # 右眼轮廓点
                eye_right = np.max(right_eye_points[:,0])
                x = int(symmetry_axis_x)  # 左边界从对称轴开始
                region_w = int(eye_right + face_w * 0.10 - x)  # 与right eye外边界一致
            
            # 垂直范围：从鼻子纵向坐标的中间到下嘴唇位置
            nose_top = landmarks[27][1]     # 鼻根
            nose_bottom = landmarks[33][1]  # 鼻子底部
            nose_middle_y = int((nose_top + nose_bottom) / 2)  # 鼻子纵向中间
            
            # 修改：下边界到下嘴唇位置而不是下巴
            lower_lip_bottom = landmarks[57][1]  # 下嘴唇底部 (landmark 57是下嘴唇中心底部)
            # 也可以考虑其他下嘴唇点：landmarks[58][1], landmarks[56][1]
            lower_lip_points = [landmarks[55][1], landmarks[56][1], landmarks[57][1], landmarks[58][1], landmarks[59][1]]
            lower_lip_bottom = max(lower_lip_points)  # 取下嘴唇最低点
            
            y = nose_middle_y
            region_h = int(lower_lip_bottom - nose_middle_y)  # 下边界改为下嘴唇
        
        # 边界检查
        img_h, img_w = img_shape
        x = max(0, min(x, img_w - region_w))
        y = max(0, min(y, img_h - region_h))
        region_w = min(region_w, img_w - x)
        region_h = min(region_h, img_h - y)
        
        return (x, y, region_w, region_h)

    def _extract_region(self, image, bbox, target_size=(90, 90)):  # 使用论文中的90x90大小
        x, y, w, h = bbox
        if w<=0 or h<=0: return None
        region = image[y:y+h, x:x+w]
        if region.size == 0: return None
        return cv2.resize(region, target_size, interpolation=cv2.INTER_AREA)

    def extract_au_regions(self, image):
        result = self._get_face_landmarks(image)
        if result is None: return {}
        landmarks, face_bbox = result
        au_regions = {}
        img_shape = image.shape[:2]
        for region_name, region_info in self.au_definitions.items():
            bbox = self._calculate_region_bbox(landmarks, face_bbox, region_info, img_shape)
            region = self._extract_region(image, bbox)
            if region is not None:
                au_regions[region_name] = region
        return au_regions

    def extract_au_channels_ordered(self, image):
        """按论文顺序返回9个AU区域的特征通道"""
        au_regions = self.extract_au_regions(image)
        if len(au_regions) == 0: 
            return None
        
        # 新的9个区域顺序
        region_order = [
            'au_region_left_eye', 'au_region_right_eye', 'au_region_2',
            'au_region_3_left', 'au_region_3_right', 'au_region_4',
            'au_region_5_left', 'au_region_5_right', 'au_region_6'
        ]
        
        out = []
        for region_name in region_order:
            if region_name in au_regions:
                reg = au_regions[region_name]
                if len(reg.shape) == 3:
                    reg = cv2.cvtColor(reg, cv2.COLOR_BGR2GRAY)
                out.append(reg.astype(np.float32) / 255.0)
            else:
                out.append(np.zeros((90, 90), dtype=np.float32))  # 使用90x90
        
        return np.stack(out, axis=0)  # 形状应该是 (9, 90, 90)

    def visualize_au_regions(self, image, output_path=None):
        """可视化9个AU区域"""
        result = self._get_face_landmarks(image)
        if result is None: 
            return None
        landmarks, face_bbox = result
        vis = image.copy()
        img_shape = image.shape[:2]
        
        # 绘制对称轴（用于调试）
        symmetry_axis_x = landmarks[30][0]
        cv2.line(vis, (int(symmetry_axis_x), 0), (int(symmetry_axis_x), image.shape[0]), (255, 255, 255), 1)
        
        # 定义颜色映射 - 9个区域
        colors = {
            'au_region_left_eye': (255, 128, 0),   # 橙色 (代替AU region #1 left)
            'au_region_right_eye': (255, 128, 0),  # 橙色 (代替AU region #1 right)
            'au_region_2': (0, 255, 0),            # 绿色
            'au_region_3_left': (255, 255, 0),     # 黄色
            'au_region_3_right': (255, 255, 0),    # 黄色
            'au_region_4': (0, 0, 255),            # 蓝色
            'au_region_5_left': (0, 255, 255),     # 青色
            'au_region_5_right': (0, 255, 255),    # 青色
            'au_region_6': (255, 0, 255)           # 紫色
        }
        
        for region_name, region_info in self.au_definitions.items():
            bbox = self._calculate_region_bbox(landmarks, face_bbox, region_info, img_shape)
            x, y, w, h = bbox
            color = colors.get(region_name, (128, 128, 128))
            cv2.rectangle(vis, (x, y), (x+w, y+h), color, 2)
            
            # 标签文本
            if 'eye' in region_name.lower():
                label = region_name.replace('au_region_', '').replace('_', ' ')
            else:
                label = region_name.replace('au_region_', '#')
            cv2.putText(vis, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        if output_path:
            cv2.imwrite(output_path, vis)
        return vis

    def create_au_grid_visualization(self, image, output_path=None):
        """创建3x4网格显示原图和9个AU区域"""
        au_regions = self.extract_au_regions(image)
        if len(au_regions) == 0: 
            return None
        
        # 按顺序排列 - 9个区域
        region_order = [
            'au_region_left_eye', 'au_region_right_eye', 'au_region_2',
            'au_region_3_left', 'au_region_3_right', 'au_region_4',
            'au_region_5_left', 'au_region_5_right', 'au_region_6'
        ]
        
        rows, cols = 4, 3  # 4行3列布局（包含原图）
        cell_size = 200
        title_height = 40
        margin = 15
        grid_height = rows*(cell_size+title_height) + (rows+1)*margin
        grid_width = cols*cell_size + (cols+1)*margin
        grid_image = np.ones((grid_height, grid_width, 3), dtype=np.uint8) * 255
        
        # 放置原始图像
        orig_resized = cv2.resize(image, (cell_size, cell_size))
        grid_image[margin:margin+cell_size, margin:margin+cell_size] = orig_resized
        cv2.putText(grid_image, "Original Face", (margin, margin+cell_size+25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        # 放置9个AU区域
        for i, region_name in enumerate(region_order):
            pos_idx = i + 1  # 跳过第一个位置（原图）
            row = pos_idx // cols
            col = pos_idx % cols
            
            y_start = margin + row*(cell_size + title_height + margin)
            x_start = margin + col*(cell_size + margin)
            
            if region_name in au_regions:
                region_img = au_regions[region_name]
                region_img = cv2.resize(region_img, (cell_size, cell_size))
            else:
                region_img = np.ones((cell_size, cell_size, 3), dtype=np.uint8) * 128
            
            grid_image[y_start:y_start+cell_size, x_start:x_start+cell_size] = region_img
            
            # 添加标题
            if 'eye' in region_name.lower():
                title = region_name.replace('au_region_', '').replace('_', ' ').title()
            else:
                title = region_name.replace('au_region_', 'AU Region #')
            cv2.putText(grid_image, title, (x_start, y_start+cell_size+25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        if output_path:
            cv2.imwrite(output_path, grid_image)
        return grid_image

    def get_au_region_info(self):
        """返回AU区域信息"""
        info = {}
        for region_name, region_data in self.au_definitions.items():
            info[region_name] = {
                'name': region_data['name'],
                'description': self._get_region_description(region_name)
            }
        return info
    
    def _get_region_description(self, region_name):
        descriptions = {
            'au_region_left_eye': '左眼区域，负责眼部动作单元检测（内边界按对称轴分割，外边界进一步扩大）',
            'au_region_right_eye': '右眼区域，负责眼部动作单元检测（内边界按对称轴分割，外边界进一步扩大）',
            'au_region_2': '眉间区域，负责眉毛的整体运动（外边界进一步扩大，上边界缩小一丢丢）',
            'au_region_3_left': '左侧面部中部，包括鼻子和下眼睑区域（以对称轴分割）',
            'au_region_3_right': '右侧面部中部，包括鼻子和下眼睑区域（以对称轴分割）',
            'au_region_4': '面部中央区域，主要是鼻子中央部分',
            'au_region_5_left': '左侧脸颊区域（外边界与left eye对齐，下边界到下嘴唇）',
            'au_region_5_right': '右侧脸颊区域（外边界与right eye对齐，下边界到下嘴唇）',
            'au_region_6': '嘴部中央和下巴区域，负责嘴部和下巴的整体运动（上边界与AU region 3下边界对齐，下边界和左右边界都扩大一丢丢）'
        }
        return descriptions.get(region_name, '未知区域')

# 使用示例
if __name__ == "__main__":
    extractor = FinalAURegionExtractor()
    
    # 测试图像
    image_path = "/home/Master/YangKY/codes/icassp/dataset/SAMM_5_class_LOSO/006/test/1/006_1_2_apex.jpg"  # 替换为你的图像路径
    if os.path.exists(image_path):
        image = cv2.imread(image_path)
        
        # 提取AU区域
        au_regions = extractor.extract_au_regions(image)
        print(f"成功提取 {len(au_regions)} 个AU区域")
        
        # 可视化AU区域边框
        vis_image = extractor.visualize_au_regions(image, "9_au_regions_visualization.jpg")
        
        # 创建网格可视化
        grid_image = extractor.create_au_grid_visualization(image, "9_au_regions_grid.jpg")
        
        # 获取特征通道
        au_channels = extractor.extract_au_channels_ordered(image)
        if au_channels is not None:
            print(f"AU特征通道形状: {au_channels.shape}")  # 应该是 (9, 90, 90)
        
        # 打印区域信息
        region_info = extractor.get_au_region_info()
        for region_name, info in region_info.items():
            print(f"{region_name}: {info['description']}")
    else:
        print(f"图像文件不存在: {image_path}")
        print("请修改image_path为正确的图像路径")