# 摄像头视频接入使用说明

## 功能概述

新增的 `WebcamCapture.vue` 组件允许用户通过电脑摄像头录制视频并提交到后端进行检测。

## 核心技术

### 1. WebRTC MediaDevices API

使用浏览器原生 API 访问摄像头：

```javascript
// 访问摄像头
const stream = await navigator.mediaDevices.getUserMedia({
  video: {
    width: { ideal: 1280 },    // 理想宽度
    height: { ideal: 720 },     // 理想高度
    facingMode: 'user'          // 'user' = 前置摄像头, 'environment' = 后置摄像头
  },
  audio: true  // 是否启用麦克风
});
```

### 2. MediaRecorder API

录制视频流：

```javascript
const mediaRecorder = new MediaRecorder(stream, {
  mimeType: 'video/webm;codecs=vp8,opus'
});

mediaRecorder.ondataavailable = (event) => {
  chunks.push(event.data);
};

mediaRecorder.onstop = () => {
  const blob = new Blob(chunks, { type: 'video/webm' });
  const file = new File([blob], 'recording.webm', { type: 'video/webm' });
};
```

## 组件集成

### 在 VideoView.vue 中集成

```vue
<script setup>
// 1. 导入组件
import WebcamCapture from '../components/WebcamCapture.vue';

// 2. 添加状态变量
const webcamShow = ref(false);

// 3. 添加打开摄像头的方法
const onWebcamClick = () => {
  detailShow.value = false;
  webcamShow.value = true;
};
</script>

<template>
  <!-- 添加摄像头录制按钮 -->
  <IconButton type="primary" plain @click="onWebcamClick">
    <template #icon>
      <IconEpVideoCamera></IconEpVideoCamera>
    </template>
    <template #default>摄像头录制</template>
  </IconButton>

  <!-- 添加组件 -->
  <WebcamCapture v-model="webcamShow" @success="onDetectionSuccess"/>
</template>
```

## 使用流程

1. **启动摄像头**
   - 点击"启动摄像头"按钮
   - 浏览器会请求摄像头权限
   - 授权后显示实时预览

2. **录制视频**
   - 点击"开始录制"按钮开始录制
   - 录制过程中会显示提示
   - 点击"停止录制"结束录制

3. **提交检测**
   - 填写视频名称和备注
   - 点击"提交检测"上传到后端

4. **关闭摄像头**
   - 录制完成后可点击"关闭摄像头"释放资源

## 浏览器兼容性

### 支持的浏览器

- ✅ Chrome/Edge 53+
- ✅ Firefox 36+
- ✅ Safari 11+
- ✅ Opera 40+

### HTTPS 要求

⚠️ **重要**: 摄像头访问需要 HTTPS 环境（开发环境的 localhost 除外）

```bash
# 开发环境可以使用 http://localhost
npm run dev

# 生产环境必须使用 HTTPS
https://your-domain.com
```

## 常见问题

### 1. 无法访问摄像头

**原因**:
- 未授权摄像头权限
- 摄像头被其他程序占用
- 浏览器不支持

**解决**:
- 检查浏览器权限设置
- 关闭其他使用摄像头的程序
- 更新浏览器版本

### 2. 录制的视频格式

默认使用 `video/webm` 格式（VP8 编码）。如需其他格式，可修改：

```javascript
// 检查浏览器支持的格式
const options = [
  'video/webm;codecs=vp9',
  'video/webm;codecs=vp8',
  'video/webm',
  'video/mp4'
];

const mimeType = options.find(option => MediaRecorder.isTypeSupported(option));
```

### 3. 后端需要 MP4 格式

如果后端只接受 MP4，需要添加转码逻辑：

**方案 A**: 前端转码（使用 FFmpeg.js）
```bash
npm install @ffmpeg/ffmpeg
```

**方案 B**: 后端转码（推荐）
- 后端接收 WebM 格式
- 使用 FFmpeg 转换为 MP4
- 处理完成后存储

### 4. 视频预览镜像问题

如果需要翻转前置摄像头预览：

```css
.video-element {
  transform: scaleX(-1); /* 水平翻转 */
}
```

## 高级配置

### 自定义视频参数

```javascript
const constraints = {
  video: {
    width: { min: 640, ideal: 1280, max: 1920 },
    height: { min: 480, ideal: 720, max: 1080 },
    aspectRatio: 16/9,
    frameRate: { ideal: 30, max: 60 },
    facingMode: 'user'
  },
  audio: {
    echoCancellation: true,
    noiseSuppression: true,
    sampleRate: 44100
  }
};
```

### 切换前后摄像头

```javascript
const switchCamera = async () => {
  const currentMode = facingMode.value === 'user' ? 'environment' : 'user';
  facingMode.value = currentMode;

  // 重启摄像头
  stopCamera();
  await startCamera();
};
```

### 拍照功能

如果需要截图功能：

```javascript
const takeSnapshot = () => {
  const canvas = document.createElement('canvas');
  canvas.width = videoRef.value.videoWidth;
  canvas.height = videoRef.value.videoHeight;

  const ctx = canvas.getContext('2d');
  ctx.drawImage(videoRef.value, 0, 0);

  canvas.toBlob((blob) => {
    const file = new File([blob], 'snapshot.jpg', { type: 'image/jpeg' });
    // 处理图片文件
  }, 'image/jpeg', 0.9);
};
```

## 性能优化

### 1. 释放资源

```javascript
// 组件卸载时务必停止所有轨道
onBeforeUnmount(() => {
  if (mediaStream.value) {
    mediaStream.value.getTracks().forEach(track => track.stop());
  }
});
```

### 2. 限制录制时长

```javascript
const MAX_RECORDING_TIME = 60000; // 60秒

const startRecording = () => {
  // ... 录制逻辑

  // 自动停止
  setTimeout(() => {
    if (isRecording.value) {
      stopRecording();
      ElMessage.warning('已达到最大录制时长');
    }
  }, MAX_RECORDING_TIME);
};
```

### 3. 监控文件大小

```javascript
let totalSize = 0;
const MAX_SIZE = 50 * 1024 * 1024; // 50MB

mediaRecorder.ondataavailable = (event) => {
  totalSize += event.data.size;

  if (totalSize > MAX_SIZE) {
    stopRecording();
    ElMessage.error('文件过大，已自动停止录制');
  }

  recordedChunks.value.push(event.data);
};
```

## 安全注意事项

1. **用户隐私**: 始终明确告知用户正在访问摄像头
2. **权限管理**: 只在需要时请求权限
3. **数据传输**: 使用 HTTPS 加密传输
4. **资源释放**: 及时释放摄像头资源

## 参考资料

- [MDN - MediaDevices.getUserMedia()](https://developer.mozilla.org/zh-CN/docs/Web/API/MediaDevices/getUserMedia)
- [MDN - MediaRecorder](https://developer.mozilla.org/zh-CN/docs/Web/API/MediaRecorder)
- [WebRTC 官方文档](https://webrtc.org/)
