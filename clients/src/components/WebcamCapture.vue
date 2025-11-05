<script setup>
import { ref, onBeforeUnmount } from 'vue';
import axios from 'axios';
import IconButton from './IconButton.vue';

const captureShow = defineModel({
  required: true,
});

const videoRef = ref(null);
const mediaStream = ref(null);
const mediaRecorder = ref(null);
const recordedChunks = ref([]);

const isRecording = ref(false);
const isPreviewing = ref(false);
const videoDetecting = ref(false);
const videoDetectionFail = ref(false);

const inputName = ref('');
const inputNote = ref('');
const recordedVideo = ref(null);

const emitEvents = defineEmits(['success']);

// 启动摄像头预览
const startCamera = async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: 'user' // 'user' 为前置摄像头, 'environment' 为后置摄像头
      },
      audio: true // 如果需要录音，设为 true
    });

    mediaStream.value = stream;
    if (videoRef.value) {
      videoRef.value.srcObject = stream;
    }
    isPreviewing.value = true;
  } catch (error) {
    ElMessage.error('无法访问摄像头: ' + error.message);
    console.error('摄像头访问错误:', error);
  }
};

// 停止摄像头
const stopCamera = () => {
  if (mediaStream.value) {
    mediaStream.value.getTracks().forEach(track => track.stop());
    mediaStream.value = null;
  }
  isPreviewing.value = false;
  if (videoRef.value) {
    videoRef.value.srcObject = null;
  }
};

// 开始录制
const startRecording = () => {
  if (!mediaStream.value) {
    ElMessage.warning('请先启动摄像头');
    return;
  }

  recordedChunks.value = [];

  const options = {
    mimeType: 'video/webm;codecs=vp8,opus'
  };

  try {
    mediaRecorder.value = new MediaRecorder(mediaStream.value, options);

    mediaRecorder.value.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) {
        recordedChunks.value.push(event.data);
      }
    };

    mediaRecorder.value.onstop = () => {
      const blob = new Blob(recordedChunks.value, { type: 'video/webm' });
      recordedVideo.value = new File([blob], 'webcam-recording.webm', { type: 'video/webm' });
      ElMessage.success('录制完成');
    };

    mediaRecorder.value.start();
    isRecording.value = true;
    ElMessage.success('开始录制');
  } catch (error) {
    ElMessage.error('录制失败: ' + error.message);
    console.error('录制错误:', error);
  }
};

// 停止录制
const stopRecording = () => {
  if (mediaRecorder.value && isRecording.value) {
    mediaRecorder.value.stop();
    isRecording.value = false;
  }
};

// 重置
const resetVideoInfo = () => {
  stopRecording();
  stopCamera();

  videoDetectionFail.value = false;
  inputName.value = '';
  inputNote.value = '';
  recordedVideo.value = null;
  recordedChunks.value = [];
};

// 创建视频检测
const createVideoDetection = () => {
  if (!recordedVideo.value) {
    ElMessage.warning('请先录制视频');
    return;
  }

  videoDetecting.value = true;
  videoDetectionFail.value = false;

  axios.postForm(`${window.location.origin}/api/videoinference`, {
    name: inputName.value,
    note: inputNote.value,
    video: recordedVideo.value,
  }).then((response) => {
    if (response.status === 200) {
      emitEvents('success', response.data.videoId);
      captureShow.value = false;
      ElMessage.success('视频检测已创建');
    } else {
      videoDetectionFail.value = true;
      ElMessage.error('视频检测创建失败');
    }
  }).catch((error) => {
    videoDetectionFail.value = true;
    ElMessage.error('提交失败: ' + error.message);
  }).finally(() => {
    videoDetecting.value = false;
  });
};

// 组件卸载时清理资源
onBeforeUnmount(() => {
  stopCamera();
});
</script>

<template>
  <ElDialog
    v-model="captureShow"
    width="640"
    align-center
    destroy-on-close
    @open="resetVideoInfo"
    @close="resetVideoInfo"
  >
    <template #header>
      <ElText class="title-content" tag="b">摄像头录制</ElText>
    </template>

    <template #default>
      <ElContainer class="main-container">
        <!-- 视频预览区域 -->
        <div class="video-preview">
          <video
            ref="videoRef"
            autoplay
            playsinline
            muted
            class="video-element"
          ></video>
          <div v-if="!isPreviewing" class="no-preview">
            <IconEpVideoCamera class="camera-icon"></IconEpVideoCamera>
            <ElText>点击下方按钮启动摄像头</ElText>
          </div>
        </div>

        <!-- 控制按钮 -->
        <ElContainer class="control-container">
          <IconButton
            v-if="!isPreviewing"
            type="primary"
            @click="startCamera"
          >
            <template #icon>
              <IconEpVideoCamera></IconEpVideoCamera>
            </template>
            <template #default>启动摄像头</template>
          </IconButton>

          <IconButton
            v-else-if="!isRecording"
            type="danger"
            @click="startRecording"
          >
            <template #icon>
              <IconEpVideoCameraFilled></IconEpVideoCameraFilled>
            </template>
            <template #default>开始录制</template>
          </IconButton>

          <IconButton
            v-else
            type="warning"
            @click="stopRecording"
          >
            <template #icon>
              <IconEpVideoStop></IconEpVideoStop>
            </template>
            <template #default>停止录制</template>
          </IconButton>

          <IconButton
            v-if="isPreviewing"
            type="info"
            @click="stopCamera"
          >
            <template #icon>
              <IconEpSwitchButton></IconEpSwitchButton>
            </template>
            <template #default>关闭摄像头</template>
          </IconButton>
        </ElContainer>

        <!-- 录制状态提示 -->
        <ElAlert
          v-if="isRecording"
          title="正在录制中..."
          type="error"
          :closable="false"
          center
        />

        <ElAlert
          v-if="recordedVideo"
          title="录制完成，可以填写信息并提交"
          type="success"
          :closable="false"
          center
        />

        <!-- 表单输入 -->
        <ElInput
          v-model="inputName"
          type="text"
          size="large"
          placeholder="请输入视频名称"
          maxlength="15"
        >
          <template #prefix>
            <IconEpCollectionTag></IconEpCollectionTag>
          </template>
        </ElInput>

        <ElInput
          v-model="inputNote"
          :autosize="{minRows: 3}"
          type="textarea"
          placeholder="请输入视频备注"
        ></ElInput>
      </ElContainer>
    </template>

    <template #footer>
      <ElContainer class="footer-container">
        <IconButton
          type="success"
          :loading="videoDetecting"
          :disabled="!recordedVideo"
          @click="createVideoDetection"
        >
          <template #icon>
            <IconEpUpload></IconEpUpload>
          </template>
          <template #loading>正在提交</template>
          <template #default>提交检测</template>
        </IconButton>

        <ElText v-if="videoDetectionFail" class="detection-fail-info" size="small" type="danger">
          <span>视频检测失败！</span>
        </ElText>
      </ElContainer>
    </template>
  </ElDialog>
</template>

<style scoped>
.main-container {
  display: flex;
  position: relative;
  width: 100%;
  margin: 0;
  border: 0;
  padding: 0;
  gap: 20px;
  flex-direction: column;
}

.title-content {
  position: relative;
  margin: 0;
  border: 0;
  padding: 0;
  user-select: none;
}

.video-preview {
  position: relative;
  width: 100%;
  height: 360px;
  background: #000;
  border-radius: 8px;
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: center;
}

.video-element {
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.no-preview {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 10px;
  color: #fff;
}

.camera-icon {
  font-size: 48px;
  opacity: 0.5;
}

.control-container {
  display: flex;
  position: relative;
  width: 100%;
  margin: 0;
  border: 0;
  padding: 0;
  gap: 10px;
  flex-direction: row;
  justify-content: center;
}

.footer-container {
  display: flex;
  position: relative;
  margin: 0;
  border: 0;
  padding: 0;
  gap: 20px;
  flex-direction: row-reverse;
  align-items: center;
}

.detection-fail-info {
  position: relative;
  margin: 0;
  border: 0;
  padding: 0;
  user-select: none;
}
</style>
