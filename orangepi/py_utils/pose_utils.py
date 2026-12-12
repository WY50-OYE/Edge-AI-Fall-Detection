import numpy as np
import cv2

CLASSES = ['person']

pose_palette = np.array([[255, 128, 0], [255, 153, 51], [255, 178, 102], [230, 230, 0], [255, 153, 255],
                         [153, 204, 255], [255, 102, 255], [255, 51, 255], [102, 178, 255], [51, 153, 255],
                         [255, 153, 153], [255, 102, 102], [255, 51, 51], [153, 255, 153], [102, 255, 102],
                         [51, 255, 51], [0, 255, 0], [0, 0, 255], [255, 0, 0], [255, 255, 255]],dtype=np.uint8)
kpt_color  = pose_palette[[16, 16, 16, 16, 16, 0, 0, 0, 0, 0, 0, 9, 9, 9, 9, 9, 9]]
skeleton = [[16, 14], [14, 12], [17, 15], [15, 13], [12, 13], [6, 12], [7, 13], [6, 7], [6, 8], 
            [7, 9], [8, 10], [9, 11], [2, 3], [1, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]
limb_color = pose_palette[[9, 9, 9, 9, 7, 7, 7, 0, 0, 0, 0, 0, 16, 16, 16, 16, 16, 16, 16]]

class DetectBox:
    def __init__(self, classId, score, xmin, ymin, xmax, ymax, keypoint):
        self.classId = classId
        self.score = score
        self.xmin = xmin
        self.ymin = ymin
        self.xmax = xmax
        self.ymax = ymax
        self.keypoint = keypoint

class PoseHelper:
    def __init__(self, img_size=(640, 640)):
        self.img_size = img_size
        self.aspect_ratio = 1.0
        self.offset_x = 0
        self.offset_y = 0

    def letterbox_resize(self, image, bg_color=56):
        target_width, target_height = self.img_size
        image_height, image_width, _ = image.shape

        self.aspect_ratio = min(target_width / image_width, target_height / image_height)
        new_width = int(image_width * self.aspect_ratio)
        new_height = int(image_height * self.aspect_ratio)

        image_resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

        result_image = np.ones((target_height, target_width, 3), dtype=np.uint8) * bg_color
        self.offset_x = (target_width - new_width) // 2
        self.offset_y = (target_height - new_height) // 2
        result_image[self.offset_y:self.offset_y + new_height, self.offset_x:self.offset_x + new_width] = image_resized
        return result_image

    def letterbox_resize_into(self, src_image, dst, bg_color=56):
        target_width, target_height = self.img_size
        image_height, image_width = src_image.shape[:2]

        self.aspect_ratio = min(target_width / image_width, target_height / image_height)
        new_width = int(image_width * self.aspect_ratio)
        new_height = int(image_height * self.aspect_ratio)

        self.offset_x = (target_width - new_width) // 2
        self.offset_y = (target_height - new_height) // 2

        dst[:] = bg_color
        cv2.resize(src_image, (new_width, new_height),
                   dst=dst[self.offset_y:self.offset_y + new_height,
                           self.offset_x:self.offset_x + new_width],
                   interpolation=cv2.INTER_AREA)

    def get_real_box(self, box):
        xmin = (box.xmin - self.offset_x) / self.aspect_ratio
        ymin = (box.ymin - self.offset_y) / self.aspect_ratio
        xmax = (box.xmax - self.offset_x) / self.aspect_ratio
        ymax = (box.ymax - self.offset_y) / self.aspect_ratio
        
        return [int(max(0, xmin)), int(max(0, ymin)), int(max(0, xmax)), int(max(0, ymax))]
        
    def get_real_keypoint(self, keypoint):
        real_kp = keypoint.copy()
        real_kp[..., 0] = (real_kp[..., 0] - self.offset_x) / self.aspect_ratio
        real_kp[..., 1] = (real_kp[..., 1] - self.offset_y) / self.aspect_ratio
        return real_kp

def IOU(xmin1, ymin1, xmax1, ymax1, xmin2, ymin2, xmax2, ymax2):
    xmin = max(xmin1, xmin2)
    ymin = max(ymin1, ymin2)
    xmax = min(xmax1, xmax2)
    ymax = min(ymax1, ymax2)

    innerWidth = xmax - xmin
    innerHeight = ymax - ymin

    innerWidth = innerWidth if innerWidth > 0 else 0
    innerHeight = innerHeight if innerHeight > 0 else 0

    innerArea = innerWidth * innerHeight

    area1 = (xmax1 - xmin1) * (ymax1 - ymin1)
    area2 = (xmax2 - xmin2) * (ymax2 - ymin2)

    total = area1 + area2 - innerArea

    return innerArea / total

def NMS(detectResult, nmsThresh=0.45):
    predBoxs = []
    sort_detectboxs = sorted(detectResult, key=lambda x: x.score, reverse=True)

    for i in range(len(sort_detectboxs)):
        xmin1 = sort_detectboxs[i].xmin
        ymin1 = sort_detectboxs[i].ymin
        xmax1 = sort_detectboxs[i].xmax
        ymax1 = sort_detectboxs[i].ymax
        classId = sort_detectboxs[i].classId

        if sort_detectboxs[i].classId != -1:
            predBoxs.append(sort_detectboxs[i])
            for j in range(i + 1, len(sort_detectboxs), 1):
                if classId == sort_detectboxs[j].classId:
                    xmin2 = sort_detectboxs[j].xmin
                    ymin2 = sort_detectboxs[j].ymin
                    xmax2 = sort_detectboxs[j].xmax
                    ymax2 = sort_detectboxs[j].ymax
                    iou = IOU(xmin1, ymin1, xmax1, ymax1, xmin2, ymin2, xmax2, ymax2)
                    if iou > nmsThresh:
                        sort_detectboxs[j].classId = -1
    return predBoxs

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def softmax(x, axis=-1):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

_DFL_INDEX = np.arange(16, dtype=np.float32).reshape(1, 1, 16)


def _decode_one_level(xywh_feat, conf, kpts_all, grid_h, grid_w, stride,
                      obj_thresh, kp_offset):
    cls_score = conf
    mask = cls_score[0, 0] >= obj_thresh
    if not mask.any():
        return []

    idxs = np.where(mask)[0]
    xywh = np.compress(mask, xywh_feat[0, :64], axis=1)   # (64, n)
    n = xywh.shape[1]
    if n == 0:
        return []

    # DFL: 64 = 4 * 16
    xywh = xywh.reshape(4, 16, n).transpose(2, 0, 1)   # (n, 4, 16)
    xywh = xywh - xywh.max(axis=2, keepdims=True)
    e = np.exp(xywh)
    soft = e / e.sum(axis=2, keepdims=True)
    xywh = (soft * _DFL_INDEX).sum(axis=2)             # (n, 4)

    h_idx = idxs // grid_w
    w_idx = idxs % grid_w
    x1 = (w_idx + 0.5) - xywh[:, 0]
    y1 = (h_idx + 0.5) - xywh[:, 1]
    x2 = (w_idx + 0.5) + xywh[:, 2]
    y2 = (h_idx + 0.5) + xywh[:, 3]
    cx = (x1 + x2) / 2.0 * stride
    cy = (y1 + y2) / 2.0 * stride
    bw = (x2 - x1) * stride
    bh = (y2 - y1) * stride
    x_min = cx - bw / 2.0
    y_min = cy - bh / 2.0
    x_max = cx + bw / 2.0
    y_max = cy + bh / 2.0

    # keypoint
    if kpts_all.ndim == 4:                  # (1, 17, 3, 8400)
        global_idx = (kp_offset + idxs).astype(np.int64)
        kp = kpts_all[0, :, :, global_idx]
    elif kpts_all.ndim == 3:
        global_idx = (kp_offset + idxs).astype(np.int64)
        kp = kpts_all[0, :, global_idx].reshape(17, 3, n).transpose(2, 0, 1)
    else:
        kp = None

    scores = cls_score[0, 0, mask].astype(np.float32)
    out = []
    for i in range(n):
        out.append(DetectBox(0, float(scores[i]),
                             float(x_min[i]), float(y_min[i]),
                             float(x_max[i]), float(y_max[i]),
                             kp[i] if kp is not None else None))
    return out


def post_process_pose_fast(outputs, obj_thresh=0.25, nms_thresh=0.45):
    outputs = list(outputs)
    for i in range(len(outputs)):
        if outputs[i].ndim == 4 and outputs[i].shape[2] == outputs[i].shape[3]:
            outputs[i] = outputs[i].reshape(outputs[i].shape[0],
                                           outputs[i].shape[1], -1)

    if len(outputs) != 4:
        return []

    def _bbox_and_conf(t):
        bbox = t[:, :64]
        c = t[:, 64:65]
        c = 1.0 / (1.0 + np.exp(-c))
        return bbox, c

    o0 = outputs[0]; o1 = outputs[1]; o2 = outputs[2]
    b0, c0 = _bbox_and_conf(o0)
    b1, c1 = _bbox_and_conf(o1)
    b2, c2 = _bbox_and_conf(o2)

    boxes = []
    boxes += _decode_one_level(np.concatenate([b0, c0], axis=1), c0,
                               outputs[3], 80, 80, 8,  obj_thresh, 0)
    boxes += _decode_one_level(np.concatenate([b1, c1], axis=1), c1,
                               outputs[3], 40, 40, 16, obj_thresh, 6400)
    boxes += _decode_one_level(np.concatenate([b2, c2], axis=1), c2,
                               outputs[3], 20, 20, 32, obj_thresh, 8000)
    return _nms_numpy(boxes, nms_thresh)


def _nms_numpy(boxes, nms_thresh=0.45):
    if not boxes:
        return []
    scores = np.array([b.score for b in boxes], dtype=np.float32)
    x1 = np.array([b.xmin for b in boxes], dtype=np.float32)
    y1 = np.array([b.ymin for b in boxes], dtype=np.float32)
    x2 = np.array([b.xmax for b in boxes], dtype=np.float32)
    y2 = np.array([b.ymax for b in boxes], dtype=np.float32)
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-5)
        order = order[1:][ovr <= nms_thresh]
    return [boxes[i] for i in keep]


def draw_pose_fast(image, boxes, pose_helper, line_color=(0, 255, 0),
                   pt_color=(0, 255, 0), kp_min=0.5):
    for box in boxes:
        rb = pose_helper.get_real_box(box)
        cv2.rectangle(image, (rb[0], rb[1]), (rb[2], rb[3]), (255, 0, 0), 2)
        cv2.putText(image, f"{CLASSES[box.classId]} {box.score:.2f}",
                    (rb[0], max(0, rb[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        rk = pose_helper.get_real_keypoint(box.keypoint)
        for a, b in skeleton:
            ia, ib = a - 1, b - 1
            if rk[ia, 2] > kp_min and rk[ib, 2] > kp_min:
                cv2.line(image,
                         (int(rk[ia, 0]), int(rk[ia, 1])),
                         (int(rk[ib, 0]), int(rk[ib, 1])),
                         line_color, 2)
        for i in range(17):
            x, y, c = rk[i]
            if c > kp_min:
                ix, iy = int(x), int(y)
                image[iy-1:iy+2, ix-1:ix+2] = pt_color
    return image


def draw_pose_fast_states(image, boxes, pose_helper, states,
                          pt_color=(0, 255, 0), kp_min=0.5,
                          default_color=(60, 220, 60)):
    try:
        from py_utils.fall_detect import STATE_COLORS
    except Exception:
        STATE_COLORS = {}
    n = len(boxes)
    use_states = (len(states) == n) if states is not None else False
    for i, box in enumerate(boxes):
        if use_states:
            s = states[i]
            key = s.value if hasattr(s, "value") else str(s)
            color = STATE_COLORS.get(key, default_color)
        else:
            color = default_color
        rb = pose_helper.get_real_box(box)
        cv2.rectangle(image, (rb[0], rb[1]), (rb[2], rb[3]), color, 2)
        cv2.putText(image, f"{CLASSES[box.classId]} {box.score:.2f}",
                    (rb[0], max(0, rb[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        rk = pose_helper.get_real_keypoint(box.keypoint)
        for a, b in skeleton:
            ia, ib = a - 1, b - 1
            if rk[ia, 2] > kp_min and rk[ib, 2] > kp_min:
                cv2.line(image,
                         (int(rk[ia, 0]), int(rk[ia, 1])),
                         (int(rk[ib, 0]), int(rk[ib, 1])),
                         color, 2)
        for k in range(17):
            x, y, c = rk[k]
            if c > kp_min:
                ix, iy = int(x), int(y)
                image[iy-1:iy+2, ix-1:ix+2] = color
    return image


def process(out, keypoints, index, model_w, model_h, stride, objectThresh=0.25):
    xywh = out[:, :64, :]
    conf = sigmoid(out[:, 64:65, :])  # class confidence
    out_boxes = []
    
    for h in range(model_h):
        for w in range(model_w):
            if conf[0, 0, (h*model_w)+w] > objectThresh:
                xywh_ = xywh[0, :, (h*model_w)+w]
                xywh_ = xywh_.reshape(1, 4, 16, 1)
                data = np.array([i for i in range(16)]).reshape(1, 1, 16, 1)
                xywh_ = softmax(xywh_, 2)
                xywh_ = np.multiply(data, xywh_)
                xywh_ = np.sum(xywh_, axis=2, keepdims=True).reshape(-1)

                xywh_temp = xywh_.copy()
                xywh_temp[0] = (w + 0.5) - xywh_[0]
                xywh_temp[1] = (h + 0.5) - xywh_[1]
                xywh_temp[2] = (w + 0.5) + xywh_[2]
                xywh_temp[3] = (h + 0.5) + xywh_[3]

                xywh_[0] = ((xywh_temp[0] + xywh_temp[2]) / 2)
                xywh_[1] = ((xywh_temp[1] + xywh_temp[3]) / 2)
                xywh_[2] = (xywh_temp[2] - xywh_temp[0])
                xywh_[3] = (xywh_temp[3] - xywh_temp[1])
                xywh_ = xywh_ * stride

                xmin = (xywh_[0] - xywh_[2] / 2) 
                ymin = (xywh_[1] - xywh_[3] / 2) 
                xmax = (xywh_[0] + xywh_[2] / 2) 
                ymax = (xywh_[1] + xywh_[3] / 2) 
                
                # Retrieve keypoint from the combined keypoint tensor (Output 3)
                # Output 3 shape: (1, 17, 3, 8400)
                # Global index calculation:
                # 80x80 grid: index 0 to 6400
                # 40x40 grid: index 6400 to 8000
                # 20x20 grid: index 8000 to 8400
                global_idx = index + (h * model_w) + w
                
                # Check the dimensionality of keypoints tensor
                if len(keypoints.shape) == 4:
                    # Format: (1, 17, 3, 8400) -> slice out the last dimension
                    keypoint = keypoints[0, :, :, global_idx]
                elif len(keypoints.shape) == 3:
                    # Format: (1, 51, 8400) -> slice out the last dimension and reshape
                    keypoint = keypoints[0, :, global_idx].reshape(17, 3)
                else:
                    # Fallback
                    keypoint = keypoints[..., global_idx].reshape(-1, 3)
                
                # Note: RKNN exported model outputs keypoints as [x, y, conf] usually
                # Sometimes it needs to be scaled by stride, sometimes it's already scaled.
                # Standard yolov8-pose keypoints in the latest export format are relative to the feature map or image.
                # Assuming it's already absolute or needs stride scaling based on typical rknn exports.
                # Let's keep it as is, if it's too small, it might need * stride or * 2
                
                box = DetectBox(0, float(conf[0, 0, (h*model_w)+w]), xmin, ymin, xmax, ymax, keypoint)
                out_boxes.append(box)

    return out_boxes

def post_process_pose(outputs, obj_thresh=0.25, nms_thresh=0.45):
    boxes = []
    outputs = list(outputs)  # Convert to list to allow modification
    
    # Reshape if outputs are 4D (1, C, H, W) to (1, C, H*W)
    for i in range(len(outputs)):
        # Only reshape bbox/cls outputs (which have H == W), do not reshape keypoints
        if len(outputs[i].shape) == 4 and outputs[i].shape[2] == outputs[i].shape[3]:
            outputs[i] = outputs[i].reshape(outputs[i].shape[0], outputs[i].shape[1], -1)

    # User provided shapes:
    # Output 0 shape: (1, 65, 80, 80)  -> Reshaped: (1, 65, 6400) (bbox + cls)
    # Output 1 shape: (1, 65, 40, 40)  -> Reshaped: (1, 65, 1600) (bbox + cls)
    # Output 2 shape: (1, 65, 20, 20)  -> Reshaped: (1, 65, 400)  (bbox + cls)
    # Output 3 shape: (1, 17, 3, 8400) -> Keypoints for all scales combined (6400+1600+400=8400)
    
    if len(outputs) == 4:
        # process stride 8 (80x80)
        boxes.extend(process(outputs[0], outputs[3], 0, 80, 80, 8, objectThresh=obj_thresh))
        # process stride 16 (40x40)
        boxes.extend(process(outputs[1], outputs[3], 6400, 40, 40, 16, objectThresh=obj_thresh))
        # process stride 32 (20x20)
        boxes.extend(process(outputs[2], outputs[3], 8000, 20, 20, 32, objectThresh=obj_thresh))
    else:
        print(f"WARNING: Unexpected number of outputs: {len(outputs)}. Cannot proceed with current post-processing.")
        return []
    
    # NMS
    pred_boxes = NMS(boxes, nmsThresh=nms_thresh)
    return pred_boxes

def draw_pose(image, boxes, pose_helper):
    for box in boxes:
        real_box = pose_helper.get_real_box(box)
        cv2.rectangle(image, (real_box[0], real_box[1]), (real_box[2], real_box[3]), (255, 0, 0), 2)
        
        text = f"{CLASSES[box.classId]} {box.score:.2f}"
        cv2.putText(image, text, (real_box[0], real_box[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        real_kp = pose_helper.get_real_keypoint(box.keypoint)
        
        for i, sk in enumerate(skeleton):
            idx1, idx2 = sk[0] - 1, sk[1] - 1
            x1, y1, conf1 = real_kp[idx1]
            x2, y2, conf2 = real_kp[idx2]
            
            if conf1 > 0.5 and conf2 > 0.5:
                color = (0, 255, 0)
                cv2.line(image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        
        for i in range(17):
            x, y, conf = real_kp[i]
            if conf > 0.5:
                color = (0, 255, 0)
                cv2.circle(image, (int(x), int(y)), 4, color, -1)
                
    return image
