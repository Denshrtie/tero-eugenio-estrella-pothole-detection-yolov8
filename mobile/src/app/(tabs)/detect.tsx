
import { useMemo, useState } from 'react';
import {
    ActivityIndicator,
    Alert,
    Image,
    Modal,
    Pressable,
    ScrollView,
    StyleSheet,
    Text,
    View,
    useColorScheme,
} from 'react-native';
import {
    GestureDetector,
    GestureHandlerRootView,
    usePanGesture,
    usePinchGesture,
    useSimultaneousGestures,
} from 'react-native-gesture-handler';
import Animated, {
    useAnimatedStyle,
    useSharedValue,
} from 'react-native-reanimated';
import { SafeAreaView, useSafeAreaInsets } from 'react-native-safe-area-context';
import * as ImagePicker from 'expo-image-picker';
import * as Location from 'expo-location';

import { Colors, Spacing, ThemeTokens, Typography } from '@/constants/theme';
import { Ionicons } from '@expo/vector-icons';
import {
    detectPotholes,
    type DetectionResponse,
} from '@/services/detectionService';
import {
    saveReport,
    checkIsReported,
} from '@/services/reportService';

type ObservationMetadata = {
    source: 'camera' | 'gallery';
    observedAt: string;
    latitude: number | null;
    longitude: number | null;
    accuracy: number | null;
    locationStatus: string;
};

export default function DetectScreen() {
    const scheme = useColorScheme();
    const colors = Colors[scheme === 'dark' ? 'dark' : 'light'];
    const insets = useSafeAreaInsets();

    const [threshold, setThreshold] = useState(25);
    const [selectedImage, setSelectedImage] = useState<string | null>(null);
    const [detectionResult, setDetectionResult] =
        useState<DetectionResponse | null>(null);
    const [isDetecting, setIsDetecting] = useState(false);
    const [detectionError, setDetectionError] = useState<string | null>(null);
    const [observation, setObservation] = useState<ObservationMetadata | null>(null);
    const [isPreparingObservation, setIsPreparingObservation] = useState(false);
    const [isSavingReport, setIsSavingReport] = useState(false);
    const [isReportSaved, setIsReportSaved] = useState(false);
    const [saveReportMessage, setSaveReportMessage] = useState<string | null>(null);
    const [previewSize, setPreviewSize] = useState({
        width: 0,
        height: 0,
    });
    const [isZoomViewerVisible, setIsZoomViewerVisible] = useState(false);
    const [zoomStageSize, setZoomStageSize] = useState({
        width: 0,
        height: 0,
    });

    // Shared transforms keep the image and its detection boxes moving together.
    const zoomScale = useSharedValue(1);
    const zoomTranslateX = useSharedValue(0);
    const zoomTranslateY = useSharedValue(0);
    const zoomOffsetX = useSharedValue(0);
    const zoomOffsetY = useSharedValue(0);

    const zoomAnimatedStyle = useAnimatedStyle(() => ({
        transform: [
            { translateX: zoomTranslateX.value },
            { translateY: zoomTranslateY.value },
            { scale: zoomScale.value },
        ],
    }));

    const pinchGesture = usePinchGesture({
        onUpdate: (event) => {
            zoomScale.value = Math.max(
                1,
                Math.min(5, zoomScale.value * event.scaleChange),
            );
        },
    });

    const panGesture = usePanGesture({
        onActivate: () => {
            zoomOffsetX.value = zoomTranslateX.value;
            zoomOffsetY.value = zoomTranslateY.value;
        },
        onUpdate: (event) => {
            zoomTranslateX.value = zoomOffsetX.value + event.translationX;
            zoomTranslateY.value = zoomOffsetY.value + event.translationY;
        },
    });

    const zoomGesture = useSimultaneousGestures(
        pinchGesture,
        panGesture,
    );

    const openZoomViewer = () => {
        zoomScale.value = 1;
        zoomTranslateX.value = 0;
        zoomTranslateY.value = 0;
        zoomOffsetX.value = 0;
        zoomOffsetY.value = 0;
        setZoomStageSize({ width: 0, height: 0 });
        setIsZoomViewerVisible(true);
    };

    const closeZoomViewer = () => {
        setIsZoomViewerVisible(false);
        zoomScale.value = 1;
        zoomTranslateX.value = 0;
        zoomTranslateY.value = 0;
        zoomOffsetX.value = 0;
        zoomOffsetY.value = 0;
    };

    const resetZoom = () => {
        zoomScale.value = 1;
        zoomTranslateX.value = 0;
        zoomTranslateY.value = 0;
        zoomOffsetX.value = 0;
        zoomOffsetY.value = 0;
    };

    const decreaseThreshold = () => {
        setThreshold((value) => Math.max(10, value - 5));
    };

    const increaseThreshold = () => {
        setThreshold((value) => Math.min(90, value + 5));
    };

    const handleImageSelection = (uri: string) => {
        setSelectedImage(uri);
        setDetectionResult(null);
        setDetectionError(null);
        setIsReportSaved(false);
        setSaveReportMessage(null);
        setObservation({
            source: 'gallery',
            observedAt: new Date().toISOString(),
            latitude: null,
            longitude: null,
            accuracy: null,
            locationStatus: 'Not recorded for gallery uploads',
        });
    };

    const captureCameraObservation = async () => {
        const observedAt = new Date().toISOString();

        // Keep the camera image usable even when location permission or GPS is unavailable.
        try {
            const permission = await Location.requestForegroundPermissionsAsync();

            if (permission.status !== 'granted') {
                setObservation({
                    source: 'camera',
                    observedAt,
                    latitude: null,
                    longitude: null,
                    accuracy: null,
                    locationStatus: 'Location permission was not granted',
                });
                return;
            }

            const current = await Location.getCurrentPositionAsync({
                accuracy: Location.Accuracy.High,
            });

            setObservation({
                source: 'camera',
                observedAt,
                latitude: current.coords.latitude,
                longitude: current.coords.longitude,
                accuracy: current.coords.accuracy,
                locationStatus: 'GPS location captured',
            });
        } catch (error) {
            console.warn('Location capture error:', error);
            setObservation({
                source: 'camera',
                observedAt,
                latitude: null,
                longitude: null,
                accuracy: null,
                locationStatus: 'GPS location unavailable',
            });
        }
    };

    const pickImage = async () => {
        try {
            const result = await ImagePicker.launchImageLibraryAsync({
                mediaTypes: ['images'],
                allowsEditing: false,
                quality: 1,
            });

            if (!result.canceled && result.assets.length > 0) {
                handleImageSelection(result.assets[0].uri);
            }
        } catch (error) {
            console.error('Image picker error:', error);

            Alert.alert(
                'Unable to select image',
                'Something went wrong while opening your gallery. Please try again.'
            );
        }
    };

    const takePhoto = async () => {
        try {
            const permissionResult =
                await ImagePicker.requestCameraPermissionsAsync();

            if (!permissionResult.granted) {
                Alert.alert(
                    'Camera permission required',
                    permissionResult.canAskAgain
                        ? 'Please allow camera access to take a road photo.'
                        : 'Camera access is disabled. Please enable camera permission for this app in your phone settings.'
                );
                return;
            }

            const result = await ImagePicker.launchCameraAsync({
                mediaTypes: ['images'],
                allowsEditing: false,
                quality: 1,
            });

            if (!result.canceled && result.assets.length > 0) {
                setIsPreparingObservation(true);
                setObservation(null);
                setSelectedImage(result.assets[0].uri);
                setDetectionResult(null);
                setDetectionError(null);

                try {
                    await captureCameraObservation();
                } finally {
                    setIsPreparingObservation(false);
                }
            }
        } catch (error) {
            console.error('Camera error:', error);

            Alert.alert(
                'Unable to open camera',
                'Something went wrong while opening your camera. Please try again.'
            );
        }
    };

    const handleDetect = async () => {
        if (!selectedImage) {
            Alert.alert(
                'No image selected',
                'Please take a photo or choose an image before running detection.'
            );
            return;
        }

        if (isDetecting) {
            return;
        }

        setIsDetecting(true);
        setDetectionError(null);
        setDetectionResult(null);
        setIsReportSaved(false);
        setSaveReportMessage(null);

        try {
            if (!observation) {
                throw new Error('Observation details are missing. Please select or capture an image again.');
            }
            const result = await detectPotholes(selectedImage, threshold, observation);
            setDetectionResult(result);

            if (result && result.observation_id) {
                checkIsReported(result.observation_id)
                    .then((alreadySaved) => {
                        setIsReportSaved(alreadySaved);
                    })
                    .catch(() => {});
            }
        } catch (error) {
            console.error('Pothole detection error:', error);

            const message =
                error instanceof Error
                    ? error.message
                    : 'An unexpected error occurred. Please try again.';

            setDetectionError(message);
        } finally {
            setIsDetecting(false);
        }
    };

    const handleSaveToReports = async () => {
        if (!detectionResult || !detectionResult.observation_id || isSavingReport || isReportSaved) {
            return;
        }

        try {
            setIsSavingReport(true);
            setSaveReportMessage(null);
            const res = await saveReport(detectionResult.observation_id);
            setIsReportSaved(true);
            setSaveReportMessage(
                res.alreadySaved
                    ? 'Already saved to Reports'
                    : 'Saved to Reports successfully!'
            );
            Alert.alert(
                'Report Saved',
                res.alreadySaved
                    ? 'This observation was already recorded in your Reports.'
                    : 'The pothole observation has been successfully saved to your Reports.',
                [{ text: 'OK' }]
            );
        } catch (error) {
            console.error('Error saving report:', error);
            const message =
                error instanceof Error
                    ? error.message
                    : 'Could not save this report. Please try again.';
            Alert.alert('Save Failed', message);
        } finally {
            setIsSavingReport(false);
        }
    };

    const removeSelectedImage = () => {
        setSelectedImage(null);
        setDetectionResult(null);
        setDetectionError(null);
        setObservation(null);
        setIsReportSaved(false);
        setSaveReportMessage(null);
    };

    const averageConfidence =
        detectionResult && detectionResult.detections.length > 0
            ? detectionResult.detections.reduce(
                (total, detection) => total + detection.confidence,
                0
            ) / detectionResult.detections.length
            : 0;

    // Calculate the actual displayed image dimensions when using resizeMode="contain".
    // This keeps the detection boxes aligned with the image, including any empty space
    // around images whose aspect ratio differs from the preview container.
    const imageDisplay = useMemo(() => {
        if (
            !detectionResult ||
            previewSize.width === 0 ||
            previewSize.height === 0
        ) {
            return null;
        }

        const imageRatio =
            detectionResult.image_width / detectionResult.image_height;
        const containerRatio = previewSize.width / previewSize.height;

        let width: number;
        let height: number;

        if (imageRatio > containerRatio) {
            width = previewSize.width;
            height = width / imageRatio;
        } else {
            height = previewSize.height;
            width = height * imageRatio;
        }

        return {
            width,
            height,
            left: (previewSize.width - width) / 2,
            top: (previewSize.height - height) / 2,
        };

    }, [detectionResult, previewSize]);

    // Fit the original image inside the full-screen viewer while preserving aspect ratio.
    const zoomImageDisplay = useMemo(() => {
        if (
            !detectionResult ||
            zoomStageSize.width === 0 ||
            zoomStageSize.height === 0
        ) {
            return null;
        }

        const imageRatio =
            detectionResult.image_width / detectionResult.image_height;
        const stageRatio = zoomStageSize.width / zoomStageSize.height;

        let width: number;
        let height: number;

        if (imageRatio > stageRatio) {
            width = zoomStageSize.width;
            height = width / imageRatio;
        } else {
            height = zoomStageSize.height;
            width = height * imageRatio;
        }

        return {
            width,
            height,
            left: (zoomStageSize.width - width) / 2,
            top: (zoomStageSize.height - height) / 2,
        };
    }, [detectionResult, zoomStageSize]);

    return (
        <SafeAreaView
            style={[styles.safeArea, { backgroundColor: colors.background }]}
            edges={['top']}
        >
            <ScrollView
                showsVerticalScrollIndicator={false}
                contentContainerStyle={[
                    styles.container,
                    { paddingBottom: insets.bottom + 95 },
                ]}
            >
                <View style={styles.header}>
                    <View style={styles.headerTextContainer}>
                        <Text style={[styles.title, Typography.heading, { color: ThemeTokens.text }]}>
                            Detect potholes
                        </Text>
                        <Text style={[styles.subtitle, Typography.body, { color: ThemeTokens.textMuted }]}>
                            Scan a road image for potential potholes.
                        </Text>
                    </View>

                    <View style={styles.aiBadge}>
                        <Text style={[styles.aiBadgeText, Typography.bodySemiBold, { color: ThemeTokens.tagText }]}>
                            YOLOv8
                        </Text>
                    </View>
                </View>

                <View
                    style={[
                        styles.previewCard,
                        {
                            backgroundColor: colors.backgroundElement,
                            borderColor: colors.border,
                        },
                    ]}
                >
                    <View style={styles.previewHeader}>
                        <View style={styles.liveIndicator}>
                            <View
                                style={[
                                    styles.liveDot,
                                    { backgroundColor: colors.success },
                                ]}
                            />
                            <Text
                                style={[
                                    styles.liveText,
                                    { color: colors.textSecondary },
                                ]}
                            >
                                {selectedImage ? 'SELECTED IMAGE' : 'CAMERA PREVIEW'}
                            </Text>
                        </View>

                        <Text
                            style={[
                                styles.previewMode,
                                { color: colors.textSecondary },
                            ]}
                        >
                            640 × 640
                        </Text>
                    </View>

                    <View
                        style={[
                            styles.cameraPlaceholder,
                            selectedImage && styles.cameraPlaceholderWithImage,
                            {
                                backgroundColor:
                                    scheme === 'dark' ? '#26352D' : '#E8EDE9',
                            },
                        ]}
                    >
                        {selectedImage ? (
                            <>
                                <View
                                    style={styles.imagePreviewContainer}
                                    onLayout={(event) => {
                                        const { width, height } = event.nativeEvent.layout;
                                        setPreviewSize({ width, height });
                                    }}
                                >
                                    <Image
                                        source={{ uri: selectedImage }}
                                        style={styles.selectedImage}
                                        resizeMode="contain"
                                    />

                                    {detectionResult && imageDisplay && (
                                        <View
                                            pointerEvents="none"
                                            style={[
                                                styles.boundingBoxLayer,
                                                {
                                                    width: imageDisplay.width,
                                                    height: imageDisplay.height,
                                                    left: imageDisplay.left,
                                                    top: imageDisplay.top,
                                                },
                                            ]}
                                        >
                                            {detectionResult.detections.map(
                                                (detection, index) => {
                                                    const box = detection.bounding_box;

                                                    const left =
                                                        (box.x1 / detectionResult.image_width) *
                                                        imageDisplay.width;
                                                    const top =
                                                        (box.y1 / detectionResult.image_height) *
                                                        imageDisplay.height;
                                                    const width =
                                                        ((box.x2 - box.x1) /
                                                            detectionResult.image_width) *
                                                        imageDisplay.width;
                                                    const height =
                                                        ((box.y2 - box.y1) /
                                                            detectionResult.image_height) *
                                                        imageDisplay.height;

                                                    return (
                                                        <View
                                                            key={`box-${index}`}
                                                            style={[
                                                                styles.boundingBox,
                                                                { left, top, width, height },
                                                            ]}
                                                        >
                                                            <View style={styles.boundingBoxNumber}>
                                                                <Text style={styles.boundingBoxNumberText}>
                                                                    {index + 1}
                                                                </Text>
                                                            </View>
                                                            <View style={styles.boundingBoxConfidence}>
                                                                <Text style={styles.boundingBoxConfidenceText}>
                                                                    {(detection.confidence * 100).toFixed(1)}%
                                                                </Text>
                                                            </View>
                                                        </View>
                                                    );
                                                }
                                            )}
                                        </View>
                                    )}
                                </View>
                                {detectionResult && (
                                    <Pressable
                                        onPress={openZoomViewer}
                                        style={styles.zoomPreviewButton}
                                        accessibilityRole="button"
                                        accessibilityLabel="Open full-screen image viewer"
                                    >
                                        <Text style={styles.zoomPreviewButtonText}>
                                            ⤢  Tap to zoom and inspect detections
                                        </Text>
                                    </Pressable>
                                )}
                            </>
                        ) : (
                            <>
                                <View style={styles.cameraIconCircle}>
                                    <Ionicons name="camera-outline" size={26} color={ThemeTokens.primary} />
                                </View>

                                <Text
                                    style={[
                                        styles.placeholderTitle,
                                        Typography.headingSemiBold,
                                        { color: ThemeTokens.text },
                                    ]}
                                >
                                    Your camera preview
                                </Text>

                                <Text
                                    style={[
                                        styles.placeholderDescription,
                                        Typography.body,
                                        { color: ThemeTokens.textMuted },
                                    ]}
                                >
                                    Take a photo or select an image from your gallery to
                                    preview it here.
                                </Text>

                                <View style={styles.cameraFrame}>
                                    <View style={[styles.corner, styles.topLeft]} />
                                    <View style={[styles.corner, styles.topRight]} />
                                    <View style={[styles.corner, styles.bottomLeft]} />
                                    <View style={[styles.corner, styles.bottomRight]} />
                                </View>
                            </>
                        )}
                    </View>

                    <View style={styles.previewFooter}>
                        <Text
                            style={[
                                styles.footerHint,
                                Typography.body,
                                { color: ThemeTokens.textMuted },
                            ]}
                        >
                            {selectedImage
                                ? detectionResult
                                    ? 'Analysis completed'
                                    : 'Image ready for analysis'
                                : 'Detection preview will appear here'}
                        </Text>
                    </View>
                </View>

                <View style={styles.actions}>
                    <Pressable
                        onPress={takePhoto}
                        style={({ pressed }) => [
                            styles.mainAction,
                            pressed && styles.pressed,
                        ]}
                    >
                        <Ionicons name="camera-outline" size={20} color={ThemeTokens.primaryDark} />
                        <Text style={[styles.mainActionText, Typography.headingSemiBold]}>
                            {selectedImage ? 'Retake Photo' : 'Open Camera'}
                        </Text>
                    </Pressable>

                    <Pressable
                        onPress={pickImage}
                        style={({ pressed }) => [
                            styles.secondaryAction,
                            pressed && styles.pressed,
                        ]}
                    >
                        <Ionicons name="image-outline" size={20} color={ThemeTokens.text} />
                        <Text style={[styles.secondaryActionText, Typography.headingSemiBold]}>
                            {selectedImage ? 'Change Image' : 'Choose Image'}
                        </Text>
                    </Pressable>
                </View>

                {selectedImage && (
                    <Pressable
                        onPress={removeSelectedImage}
                        disabled={isDetecting}
                        style={styles.removeImageButton}
                    >
                        <Text
                            style={[styles.removeImageText, Typography.bodySemiBold, { color: ThemeTokens.destructive }]}
                        >
                            Remove selected image
                        </Text>
                    </Pressable>
                )}

                <Pressable
                    onPress={handleDetect}
                    disabled={
                        !selectedImage ||
                        !observation ||
                        isPreparingObservation ||
                        isDetecting
                    }
                    style={({ pressed }) => {
                        const isDisabled =
                            !selectedImage ||
                            !observation ||
                            isPreparingObservation ||
                            isDetecting;
                        return [
                            styles.detectButton,
                            isDisabled ? styles.detectButtonDisabled : styles.detectButtonEnabled,
                            pressed && !isDisabled && styles.pressed,
                        ];
                    }}
                >
                    {isPreparingObservation ? (
                        <>
                            <ActivityIndicator color={ThemeTokens.primaryDark} />
                            <Text style={[styles.detectButtonText, Typography.headingSemiBold]}>
                                Preparing observation...
                            </Text>
                        </>
                    ) : isDetecting ? (
                        <>
                            <ActivityIndicator color={ThemeTokens.primaryDark} />
                            <Text style={[styles.detectButtonText, Typography.headingSemiBold]}>
                                Analyzing image...
                            </Text>
                        </>
                    ) : (
                        <>
                            <Ionicons
                                name="search-outline"
                                size={20}
                                color={
                                    !selectedImage || !observation
                                        ? ThemeTokens.textMuted
                                        : ThemeTokens.primaryDark
                                }
                            />
                            <Text
                                style={[
                                    styles.detectButtonText,
                                    Typography.headingSemiBold,
                                    {
                                        color:
                                            !selectedImage || !observation
                                                ? ThemeTokens.textMuted
                                                : ThemeTokens.primaryDark,
                                    },
                                ]}
                            >
                                Detect Potholes
                            </Text>
                        </>
                    )}
                </Pressable>

                <View
                    style={[
                        styles.settingsCard,
                        {
                            backgroundColor: colors.backgroundElement,
                            borderColor: colors.border,
                        },
                    ]}
                >
                    <View style={styles.settingsHeader}>
                        <View style={styles.settingsHeaderText}>
                            <Text style={[styles.sectionTitle, { color: colors.text }]}>
                                Detection settings
                            </Text>
                            <Text
                                style={[
                                    styles.sectionSubtitle,
                                    { color: colors.textSecondary },
                                ]}
                            >
                                Adjust the minimum confidence score.
                            </Text>
                        </View>

                        <View
                            style={[
                                styles.thresholdBadge,
                                { backgroundColor: colors.backgroundSelected },
                            ]}
                        >
                            <Text
                                style={[
                                    styles.thresholdValue,
                                    { color: colors.primary },
                                ]}
                            >
                                {threshold}%
                            </Text>
                        </View>
                    </View>

                    <View style={styles.thresholdControls}>
                        <Pressable
                            onPress={decreaseThreshold}
                            disabled={threshold <= 10 || isDetecting}
                            style={[
                                styles.adjustButton,
                                { backgroundColor: colors.backgroundSelected },
                                (threshold <= 10 || isDetecting) && styles.disabled,
                            ]}
                        >
                            <Text style={[styles.adjustText, { color: colors.primary }]}>
                                −
                            </Text>
                        </Pressable>

                        <View style={styles.thresholdTrackContainer}>
                            <View
                                style={[
                                    styles.thresholdTrack,
                                    { backgroundColor: colors.border },
                                ]}
                            >
                                <View
                                    style={[
                                        styles.thresholdFill,
                                        {
                                            width: `${threshold}%`,
                                            backgroundColor: colors.primary,
                                        },
                                    ]}
                                />
                            </View>

                            <View style={styles.thresholdLabels}>
                                <Text
                                    style={[
                                        styles.rangeLabel,
                                        { color: colors.textSecondary },
                                    ]}
                                >
                                    10%
                                </Text>
                                <Text
                                    style={[
                                        styles.rangeLabel,
                                        { color: colors.textSecondary },
                                    ]}
                                >
                                    90%
                                </Text>
                            </View>
                        </View>

                        <Pressable
                            onPress={increaseThreshold}
                            disabled={threshold >= 90 || isDetecting}
                            style={[
                                styles.adjustButton,
                                { backgroundColor: colors.backgroundSelected },
                                (threshold >= 90 || isDetecting) && styles.disabled,
                            ]}
                        >
                            <Text style={[styles.adjustText, { color: colors.primary }]}>
                                +
                            </Text>
                        </Pressable>
                    </View>

                    <Text
                        style={[
                            styles.settingsHint,
                            { color: colors.textSecondary },
                        ]}
                    >
                        Lower values may detect more potholes but can produce more
                        false positives.
                    </Text>
                </View>

                <View
                    style={[
                        styles.resultCard,
                        {
                            backgroundColor: colors.backgroundElement,
                            borderColor: colors.border,
                        },
                    ]}
                >
                    <View style={styles.resultHeader}>
                        <Text style={[styles.sectionTitle, { color: colors.text }]}>
                            Detection results
                        </Text>

                        <View
                            style={[
                                styles.pendingBadge,
                                { backgroundColor: colors.backgroundSelected },
                            ]}
                        >
                            <Text
                                style={[
                                    styles.pendingText,
                                    { color: colors.textSecondary },
                                ]}
                            >
                                {isDetecting
                                    ? 'Processing'
                                    : detectionError
                                        ? 'Failed'
                                        : detectionResult
                                            ? 'Completed'
                                            : 'Awaiting scan'}
                            </Text>
                        </View>
                    </View>

                    {isDetecting ? (
                        <View style={styles.resultEmpty}>
                            <ActivityIndicator
                                size="large"
                                color={colors.primary}
                            />
                            <Text
                                style={[styles.emptyTitle, { color: colors.text }]}
                            >
                                Analyzing your image
                            </Text>
                            <Text
                                style={[
                                    styles.emptyDescription,
                                    { color: colors.textSecondary },
                                ]}
                            >
                                YOLOv8 is processing your image. Please wait.
                            </Text>
                        </View>
                    ) : detectionError ? (
                        <View style={styles.resultEmpty}>
                            <Text style={styles.resultIcon}>!</Text>
                            <Text
                                style={[styles.emptyTitle, { color: colors.danger }]}
                            >
                                Detection failed
                            </Text>
                            <Text
                                style={[
                                    styles.emptyDescription,
                                    { color: colors.textSecondary },
                                ]}
                            >
                                {detectionError}
                            </Text>

                            <Pressable
                                onPress={handleDetect}
                                style={[
                                    styles.retryButton,
                                    { backgroundColor: colors.backgroundSelected },
                                ]}
                            >
                                <Text
                                    style={[
                                        styles.retryButtonText,
                                        { color: colors.primary },
                                    ]}
                                >
                                    Try again
                                </Text>
                            </Pressable>
                        </View>
                    ) : detectionResult ? (
                        <View style={styles.detectionDetails}>
                            <View style={styles.resultSummary}>
                                <Text
                                    style={[
                                        styles.detectionCount,
                                        { color: colors.primary },
                                    ]}
                                >
                                    {detectionResult.pothole_count}
                                </Text>
                                <Text
                                    style={[
                                        styles.detectionSummaryText,
                                        { color: colors.textSecondary },
                                    ]}
                                >
                                    {detectionResult.pothole_count === 1
                                        ? 'pothole detected'
                                        : 'potholes detected'}
                                </Text>
                            </View>

                            {detectionResult.detections.length > 0 ? (
                                <>
                                    <View
                                        style={[
                                            styles.resultDivider,
                                            { backgroundColor: colors.border },
                                        ]}
                                    />

                                    <Text
                                        style={[
                                            styles.detectionListTitle,
                                            { color: colors.text },
                                        ]}
                                    >
                                        Individual detections
                                    </Text>

                                    {detectionResult.detections.map(
                                        (detection, index) => (
                                            <View
                                                key={`${index}-${detection.confidence}`}
                                                style={[
                                                    styles.detectionRow,
                                                    {
                                                        backgroundColor:
                                                            colors.background,
                                                        borderColor: colors.border,
                                                    },
                                                ]}
                                            >
                                                <View style={styles.detectionRowLeft}>
                                                    <Text
                                                        style={[
                                                            styles.detectionName,
                                                            { color: colors.text },
                                                        ]}
                                                    >
                                                        Pothole {index + 1}
                                                    </Text>
                                                    <Text
                                                        style={[
                                                            styles.detectionClass,
                                                            {
                                                                color: colors.textSecondary,
                                                            },
                                                        ]}
                                                    >
                                                        {detection.label}
                                                    </Text>
                                                </View>

                                                <Text
                                                    style={[
                                                        styles.detectionConfidence,
                                                        { color: colors.primary },
                                                    ]}
                                                >
                                                    {(
                                                        detection.confidence * 100
                                                    ).toFixed(1)}
                                                    %
                                                </Text>
                                            </View>
                                        )
                                    )}
                                </>
                            ) : (
                                <Text
                                    style={[
                                        styles.emptyDescription,
                                        { color: colors.textSecondary },
                                    ]}
                                >
                                    No potholes were detected above the selected
                                    confidence threshold.
                                </Text>
                            )}
                        </View>
                    ) : (
                        <View style={styles.resultEmpty}>
                            <Text style={styles.resultIcon}>⌕</Text>
                            <Text
                                style={[styles.emptyTitle, { color: colors.text }]}
                            >
                                No image analyzed yet
                            </Text>
                            <Text
                                style={[
                                    styles.emptyDescription,
                                    { color: colors.textSecondary },
                                ]}
                            >
                                {selectedImage
                                    ? 'Your image is ready. Tap Detect Potholes to run the YOLOv8 model.'
                                    : 'Capture a road image or select one from your gallery to view AI detection results.'}
                            </Text>
                        </View>
                    )}

                    {detectionResult && observation && (
                        <View style={[styles.observationCard, { backgroundColor: colors.background, borderColor: colors.border }]}>
                            <Text style={[styles.observationTitle, { color: colors.text }]}>Observation details</Text>
                            <Text style={[styles.observationLine, { color: colors.textSecondary }]}>
                                Source: {observation.source === 'camera' ? 'Camera capture' : 'Gallery upload'}
                            </Text>
                            <Text style={[styles.observationLine, { color: colors.textSecondary }]}>
                                {observation.source === 'camera' ? 'Captured at' : 'Selected at'}: {new Date(observation.observedAt).toLocaleString()}
                            </Text>
                            {observation.latitude !== null && observation.longitude !== null ? (
                                <>
                                    <Text style={[styles.observationLine, { color: colors.textSecondary }]}>
                                        Latitude: {observation.latitude.toFixed(6)}
                                    </Text>
                                    <Text style={[styles.observationLine, { color: colors.textSecondary }]}>
                                        Longitude: {observation.longitude.toFixed(6)}
                                    </Text>
                                    <Text style={[styles.observationLine, { color: colors.textSecondary }]}>
                                        GPS accuracy: {observation.accuracy !== null ? `±${Math.round(observation.accuracy)} m` : 'Not available'}
                                    </Text>
                                </>
                            ) : (
                                <Text style={[styles.observationLine, { color: colors.textSecondary }]}>
                                    Location: {observation.locationStatus}
                                </Text>
                            )}
                        </View>
                    )}

                    <View
                        style={[
                            styles.resultDivider,
                            { backgroundColor: colors.border },
                        ]}
                    />

                    <View style={styles.resultStats}>
                        <View style={styles.resultStat}>
                            <Text
                                style={[
                                    styles.resultNumber,
                                    { color: colors.text },
                                ]}
                            >
                                {detectionResult
                                    ? detectionResult.pothole_count
                                    : '—'}
                            </Text>
                            <Text
                                style={[
                                    styles.resultLabel,
                                    { color: colors.textSecondary },
                                ]}
                            >
                                Detections
                            </Text>
                        </View>

                        <View
                            style={[
                                styles.statDivider,
                                { backgroundColor: colors.border },
                            ]}
                        />

                        <View style={styles.resultStat}>
                            <Text
                                style={[
                                    styles.resultNumber,
                                    { color: colors.text },
                                ]}
                            >
                                {detectionResult &&
                                    detectionResult.detections.length > 0
                                    ? `${(averageConfidence * 100).toFixed(1)}%`
                                    : detectionResult
                                        ? '0%'
                                        : '—'}
                            </Text>
                            <Text
                                style={[
                                    styles.resultLabel,
                                    { color: colors.textSecondary },
                                ]}
                            >
                                Avg. confidence
                            </Text>
                        </View>
                    </View>

                    {detectionResult && (
                        <View style={styles.saveReportSection}>
                            <Pressable
                                onPress={handleSaveToReports}
                                disabled={isSavingReport || isReportSaved}
                                style={({ pressed }) => [
                                    styles.saveReportButton,
                                    isReportSaved
                                        ? {
                                            backgroundColor: colors.backgroundSelected,
                                            borderColor: colors.primary,
                                            borderWidth: 1,
                                        }
                                        : { backgroundColor: colors.primary },
                                    pressed && !isReportSaved && styles.pressed,
                                ]}
                            >
                                {isSavingReport ? (
                                    <View style={styles.saveReportButtonContent}>
                                        <ActivityIndicator size="small" color="#0D110F" />
                                        <Text style={[styles.saveReportButtonText, { color: '#0D110F' }]}>
                                            Saving to Reports...
                                        </Text>
                                    </View>
                                ) : isReportSaved ? (
                                    <View style={styles.saveReportButtonContent}>
                                        <Text style={[styles.saveReportButtonIcon, { color: colors.primary }]}>✓</Text>
                                        <Text style={[styles.saveReportButtonText, { color: colors.primary }]}>
                                            Saved to Reports
                                        </Text>
                                    </View>
                                ) : (
                                    <View style={styles.saveReportButtonContent}>
                                        <Text style={[styles.saveReportButtonIcon, { color: '#0D110F' }]}>📋</Text>
                                        <Text style={[styles.saveReportButtonText, { color: '#0D110F' }]}>
                                            Save to Reports
                                        </Text>
                                    </View>
                                )}
                            </Pressable>

                            {saveReportMessage && (
                                <Text style={[styles.saveReportStatusMessage, { color: colors.primary }]}>
                                    {saveReportMessage}
                                </Text>
                            )}
                        </View>
                    )}

                    {detectionResult && (
                        <Text
                            style={[
                                styles.thresholdUsed,
                                { color: colors.textSecondary },
                            ]}
                        >
                            Confidence threshold used:{' '}
                            {(
                                detectionResult.confidence_threshold * 100
                            ).toFixed(0)}
                            %
                        </Text>
                    )}
                </View>

                <Text
                    style={[
                        styles.disclaimer,
                        { color: colors.textSecondary },
                    ]}
                >
                    AI-generated detections are preliminary observations and should
                    be reviewed before submitting a report.
                </Text>
            </ScrollView>

            <Modal
                visible={isZoomViewerVisible}
                animationType="fade"
                onRequestClose={closeZoomViewer}
                statusBarTranslucent
            >
                <GestureHandlerRootView style={styles.zoomGestureRoot}>
                    <View style={styles.zoomModal}>
                        <View style={styles.zoomHeader}>
                            <View>
                                <Text style={styles.zoomTitle}>Detection image</Text>
                                <Text style={styles.zoomSubtitle}>
                                    Pinch to zoom · Drag to inspect
                                </Text>
                            </View>
                            <View style={styles.zoomHeaderActions}>
                                <Pressable
                                    onPress={resetZoom}
                                    style={styles.zoomControlButton}
                                    accessibilityRole="button"
                                    accessibilityLabel="Reset zoom"
                                >
                                    <Text style={styles.zoomControlText}>Reset</Text>
                                </Pressable>
                                <Pressable
                                    onPress={closeZoomViewer}
                                    style={styles.zoomCloseButton}
                                    accessibilityRole="button"
                                    accessibilityLabel="Close image viewer"
                                >
                                    <Text style={styles.zoomCloseText}>✕</Text>
                                </Pressable>
                            </View>
                        </View>

                        <View
                            style={styles.zoomStage}
                            onLayout={(event) => {
                                const { width, height } = event.nativeEvent.layout;
                                setZoomStageSize({ width, height });
                            }}
                        >
                            {selectedImage && detectionResult && zoomImageDisplay && (
                                <GestureDetector gesture={zoomGesture}>
                                    <Animated.View
                                        style={[
                                            styles.zoomCanvas,
                                            {
                                                width: zoomImageDisplay.width,
                                                height: zoomImageDisplay.height,
                                                left: zoomImageDisplay.left,
                                                top: zoomImageDisplay.top,
                                            },
                                            zoomAnimatedStyle,
                                        ]}
                                    >
                                        <Image
                                            source={{ uri: selectedImage }}
                                            style={styles.zoomImage}
                                            resizeMode="stretch"
                                        />

                                        <View
                                            pointerEvents="none"
                                            style={StyleSheet.absoluteFill}
                                        >
                                            {detectionResult.detections.map(
                                                (detection, index) => {
                                                    const box = detection.bounding_box;
                                                    const left =
                                                        (box.x1 / detectionResult.image_width) *
                                                        zoomImageDisplay.width;
                                                    const top =
                                                        (box.y1 / detectionResult.image_height) *
                                                        zoomImageDisplay.height;
                                                    const width =
                                                        ((box.x2 - box.x1) /
                                                            detectionResult.image_width) *
                                                        zoomImageDisplay.width;
                                                    const height =
                                                        ((box.y2 - box.y1) /
                                                            detectionResult.image_height) *
                                                        zoomImageDisplay.height;

                                                    return (
                                                        <View
                                                            key={`zoom-box-${index}`}
                                                            style={[
                                                                styles.boundingBox,
                                                                { left, top, width, height },
                                                            ]}
                                                        >
                                                            <View style={styles.boundingBoxNumber}>
                                                                <Text style={styles.boundingBoxNumberText}>
                                                                    {index + 1}
                                                                </Text>
                                                            </View>
                                                            <View style={styles.boundingBoxConfidence}>
                                                                <Text style={styles.boundingBoxConfidenceText}>
                                                                    {(detection.confidence * 100).toFixed(1)}%
                                                                </Text>
                                                            </View>
                                                        </View>
                                                    );
                                                },
                                            )}
                                        </View>
                                    </Animated.View>
                                </GestureDetector>
                            )}
                        </View>

                        {detectionResult && (
                            <View style={styles.zoomLegend}>
                                <Text style={styles.zoomLegendTitle}>
                                    Detected potholes
                                </Text>
                                <View style={styles.zoomLegendItems}>
                                    {detectionResult.detections.map((detection, index) => (
                                        <View
                                            key={`zoom-legend-${index}`}
                                            style={styles.zoomLegendItem}
                                        >
                                            <View style={styles.zoomLegendNumber}>
                                                <Text style={styles.zoomLegendNumberText}>
                                                    {index + 1}
                                                </Text>
                                            </View>
                                            <Text style={styles.zoomLegendLabel}>
                                                Pothole {index + 1}
                                            </Text>
                                            <Text style={styles.zoomLegendConfidence}>
                                                {(detection.confidence * 100).toFixed(1)}%
                                            </Text>
                                        </View>
                                    ))}
                                </View>
                            </View>
                        )}
                    </View>
                </GestureHandlerRootView>
            </Modal>
        </SafeAreaView>
    );
}

const styles = StyleSheet.create({
    safeArea: {
        flex: 1,
    },
    container: {
        padding: Spacing.four,
        paddingBottom: 40,
        gap: 20,
    },
    header: {
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'space-between',
        marginTop: Spacing.two,
        marginBottom: Spacing.two,
    },
    headerTextContainer: {
        flex: 1,
        paddingRight: Spacing.two,
    },
    title: {
        fontSize: 28,
        color: ThemeTokens.text,
        letterSpacing: -0.6,
    },
    subtitle: {
        fontSize: 14,
        color: ThemeTokens.textMuted,
        marginTop: 4,
    },
    aiBadge: {
        backgroundColor: ThemeTokens.tagBg,
        paddingHorizontal: 12,
        paddingVertical: 6,
        borderRadius: ThemeTokens.tagRadius,
    },
    aiBadgeText: {
        fontSize: 12,
        color: ThemeTokens.tagText,
    },
    previewCard: {
        backgroundColor: ThemeTokens.card,
        borderColor: ThemeTokens.cardBorder,
        borderRadius: ThemeTokens.cardRadius,
        borderWidth: 1,
        padding: 16,
    },
    previewHeader: {
        flexDirection: 'row',
        justifyContent: 'space-between',
        alignItems: 'center',
        paddingHorizontal: 4,
        paddingVertical: 7,
    },
    liveIndicator: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 7,
    },
    liveDot: {
        width: 7,
        height: 7,
        borderRadius: 5,
        backgroundColor: ThemeTokens.primary,
    },
    liveText: {
        color: ThemeTokens.textMuted,
        fontSize: 10,
        fontWeight: '700',
        letterSpacing: 1,
    },
    previewMode: {
        color: ThemeTokens.textMuted,
        fontSize: 11,
        fontWeight: '600',
    },
    cameraPlaceholder: {
        minHeight: 245,
        borderRadius: 18,
        alignItems: 'center',
        justifyContent: 'center',
        padding: 25,
        overflow: 'hidden',
        backgroundColor: '#071611',
    },
    cameraPlaceholderWithImage: {
        padding: 0,
        alignItems: 'stretch',
    },
    imagePreviewContainer: {
        width: '100%',
        height: 245,
        position: 'relative',
        overflow: 'hidden',
        borderRadius: 13,
    },
    selectedImage: {
        width: '100%',
        height: 245,
        borderRadius: 13,
    },
    boundingBoxLayer: {
        position: 'absolute',
    },
    boundingBox: {
        position: 'absolute',
        borderWidth: 2,
        borderColor: '#22C55E',
        backgroundColor: 'rgba(34, 197, 94, 0.08)',
    },
    boundingBoxNumber: {
        position: 'absolute',
        top: -13,
        left: -13,
        width: 25,
        height: 25,
        borderRadius: 13,
        alignItems: 'center',
        justifyContent: 'center',
        backgroundColor: '#15803D',
        borderWidth: 2,
        borderColor: '#FFFFFF',
        zIndex: 2,
        elevation: 3,
    },
    boundingBoxNumberText: {
        color: '#FFFFFF',
        fontSize: 11,
        fontWeight: '900',
        lineHeight: 14,
    },
    boundingBoxConfidence: {
        position: 'absolute',
        top: -11,
        right: 4,
        paddingHorizontal: 6,
        paddingVertical: 2,
        borderRadius: 4,
        backgroundColor: '#15803D',
        borderWidth: 1,
        borderColor: '#FFFFFF',
        zIndex: 2,
        elevation: 3,
    },
    boundingBoxConfidenceText: {
        color: '#FFFFFF',
        fontSize: 10,
        fontWeight: '900',
        lineHeight: 13,
    },
    zoomPreviewButton: {
        alignSelf: 'center',
        paddingHorizontal: 12,
        paddingVertical: 9,
        marginTop: 8,
        borderRadius: 9,
        backgroundColor: 'rgba(24, 88, 68, 0.10)',
    },
    zoomPreviewButtonText: {
        color: '#185844',
        fontSize: 11,
        fontWeight: '700',
    },
    zoomGestureRoot: {
        flex: 1,
    },
    zoomModal: {
        flex: 1,
        backgroundColor: '#101713',
        paddingTop: 48,
        paddingBottom: 24,
    },
    zoomHeader: {
        minHeight: 58,
        paddingHorizontal: 18,
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'space-between',
    },
    zoomTitle: {
        color: '#FFFFFF',
        fontSize: 17,
        fontWeight: '800',
    },
    zoomSubtitle: {
        color: '#B8C5BD',
        fontSize: 11,
        marginTop: 4,
    },
    zoomHeaderActions: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 10,
    },
    zoomControlButton: {
        paddingHorizontal: 13,
        paddingVertical: 9,
        borderRadius: 9,
        backgroundColor: '#26352D',
    },
    zoomControlText: {
        color: '#FFFFFF',
        fontSize: 12,
        fontWeight: '700',
    },
    zoomCloseButton: {
        width: 36,
        height: 36,
        borderRadius: 18,
        alignItems: 'center',
        justifyContent: 'center',
        backgroundColor: '#26352D',
    },
    zoomCloseText: {
        color: '#FFFFFF',
        fontSize: 17,
        fontWeight: '700',
    },
    zoomStage: {
        flex: 1,
        marginTop: 12,
        marginBottom: 12,
        overflow: 'hidden',
        position: 'relative',
    },
    zoomCanvas: {
        position: 'absolute',
    },
    zoomImage: {
        width: '100%',
        height: '100%',
    },
    zoomLegend: {
        paddingHorizontal: 18,
        paddingTop: 10,
    },
    zoomLegendTitle: {
        color: '#FFFFFF',
        fontSize: 12,
        fontWeight: '800',
        marginBottom: 9,
    },
    zoomLegendItems: {
        flexDirection: 'row',
        flexWrap: 'wrap',
        gap: 8,
    },
    zoomLegendItem: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 6,
        paddingHorizontal: 9,
        paddingVertical: 7,
        borderRadius: 9,
        backgroundColor: '#26352D',
    },
    zoomLegendNumber: {
        width: 18,
        height: 18,
        borderRadius: 9,
        backgroundColor: '#22C55E',
        alignItems: 'center',
        justifyContent: 'center',
    },
    zoomLegendNumberText: {
        color: '#FFFFFF',
        fontSize: 10,
        fontWeight: '900',
    },
    zoomLegendLabel: {
        color: '#FFFFFF',
        fontSize: 10,
        fontWeight: '600',
    },
    zoomLegendConfidence: {
        color: '#8DE0A9',
        fontSize: 10,
        fontWeight: '800',
    },
    cameraIconCircle: {
        width: 58,
        height: 58,
        borderRadius: 29,
        backgroundColor: '#FFFFFF',
        alignItems: 'center',
        justifyContent: 'center',
        marginBottom: 14,
    },
    cameraIcon: {
        fontSize: 25,
    },
    placeholderTitle: {
        fontSize: 16,
        fontWeight: '700',
        marginBottom: 7,
    },
    placeholderDescription: {
        fontSize: 12,
        lineHeight: 18,
        textAlign: 'center',
        maxWidth: 240,
    },
    cameraFrame: {
        position: 'absolute',
        top: 14,
        bottom: 14,
        left: 14,
        right: 14,
    },
    corner: {
        position: 'absolute',
        width: 22,
        height: 22,
        borderColor: ThemeTokens.primary,
    },
    topLeft: {
        top: 0,
        left: 0,
        borderTopWidth: 2,
        borderLeftWidth: 2,
    },
    topRight: {
        top: 0,
        right: 0,
        borderTopWidth: 2,
        borderRightWidth: 2,
    },
    bottomLeft: {
        bottom: 0,
        left: 0,
        borderBottomWidth: 2,
        borderLeftWidth: 2,
    },
    bottomRight: {
        bottom: 0,
        right: 0,
        borderBottomWidth: 2,
        borderRightWidth: 2,
    },
    previewFooter: {
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'space-between',
        flexWrap: 'wrap',
        gap: 8,
        paddingHorizontal: 4,
        paddingTop: 10,
    },
    footerHint: {
        fontSize: 11,
        color: ThemeTokens.textMuted,
    },
    modelBadge: {
        paddingHorizontal: 10,
        paddingVertical: 4,
        borderRadius: ThemeTokens.tagRadius,
        backgroundColor: ThemeTokens.tagBg,
    },
    modelText: {
        fontSize: 11,
        fontWeight: '700',
        color: ThemeTokens.tagText,
    },
    actions: {
        flexDirection: 'row',
        gap: 12,
    },
    mainAction: {
        flex: 1,
        height: ThemeTokens.buttonHeight,
        borderRadius: 26,
        backgroundColor: ThemeTokens.primary,
        flexDirection: 'row',
        justifyContent: 'center',
        alignItems: 'center',
        gap: 8,
    },
    mainActionText: {
        color: ThemeTokens.primaryDark,
        fontSize: 14,
        fontWeight: '700',
    },
    secondaryAction: {
        flex: 1,
        height: ThemeTokens.buttonHeight,
        borderRadius: 26,
        backgroundColor: ThemeTokens.elevated,
        borderWidth: 1,
        borderColor: ThemeTokens.secondaryBorder,
        flexDirection: 'row',
        justifyContent: 'center',
        alignItems: 'center',
        gap: 8,
    },
    secondaryActionText: {
        color: ThemeTokens.text,
        fontSize: 14,
        fontWeight: '700',
    },
    pressed: {
        opacity: 0.8,
        transform: [{ scale: 0.985 }],
    },
    removeImageButton: {
        alignSelf: 'center',
        paddingVertical: 6,
    },
    removeImageText: {
        fontSize: 13,
        fontWeight: '600',
        color: ThemeTokens.destructive,
    },
    detectButton: {
        height: ThemeTokens.buttonHeight,
        borderRadius: 26,
        flexDirection: 'row',
        justifyContent: 'center',
        alignItems: 'center',
        gap: 8,
    },
    detectButtonEnabled: {
        backgroundColor: ThemeTokens.primary,
    },
    detectButtonDisabled: {
        backgroundColor: ThemeTokens.elevated,
        borderWidth: 1,
        borderColor: ThemeTokens.secondaryBorder,
    },
    detectButtonText: {
        fontSize: 15,
        fontWeight: '700',
        letterSpacing: 0.2,
    },
    settingsCard: {
        backgroundColor: ThemeTokens.card,
        borderColor: ThemeTokens.cardBorder,
        borderRadius: ThemeTokens.cardRadius,
        borderWidth: 1,
        padding: 20,
        gap: 16,
    },
    settingsHeader: {
        flexDirection: 'row',
        justifyContent: 'space-between',
        alignItems: 'center',
        gap: 10,
    },
    settingsHeaderText: {
        flex: 1,
        flexShrink: 1,
    },
    sectionTitle: {
        color: ThemeTokens.text,
        fontSize: 16,
        fontWeight: '700',
    },
    sectionSubtitle: {
        color: ThemeTokens.textMuted,
        fontSize: 12,
        marginTop: 3,
    },
    thresholdBadge: {
        flexShrink: 0,
        paddingHorizontal: 12,
        paddingVertical: 5,
        borderRadius: ThemeTokens.tagRadius,
        backgroundColor: ThemeTokens.tagBg,
    },
    thresholdValue: {
        fontSize: 14,
        fontWeight: '800',
        color: ThemeTokens.tagText,
    },
    thresholdControls: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 12,
    },
    adjustButton: {
        width: 44,
        height: 44,
        borderRadius: 22,
        backgroundColor: ThemeTokens.elevated,
        borderWidth: 1,
        borderColor: ThemeTokens.secondaryBorder,
        alignItems: 'center',
        justifyContent: 'center',
    },
    adjustText: {
        fontSize: 22,
        fontWeight: '700',
        color: ThemeTokens.primary,
    },
    disabled: {
        opacity: 0.4,
    },
    thresholdTrackContainer: {
        flex: 1,
        gap: 7,
    },
    thresholdTrack: {
        height: 6,
        borderRadius: 3,
        overflow: 'hidden',
        backgroundColor: ThemeTokens.elevated,
    },
    thresholdFill: {
        height: '100%',
        borderRadius: 3,
        backgroundColor: ThemeTokens.primary,
    },
    thresholdLabels: {
        flexDirection: 'row',
        justifyContent: 'space-between',
    },
    rangeLabel: {
        fontSize: 11,
        color: ThemeTokens.textMuted,
    },
    settingsHint: {
        fontSize: 12,
        lineHeight: 17,
        color: ThemeTokens.textMuted,
    },
    resultCard: {
        backgroundColor: ThemeTokens.card,
        borderColor: ThemeTokens.cardBorder,
        borderRadius: ThemeTokens.cardRadius,
        borderWidth: 1,
        padding: 20,
        gap: 16,
    },
    resultHeader: {
        flexDirection: 'row',
        justifyContent: 'space-between',
        alignItems: 'center',
        gap: 8,
    },
    pendingBadge: {
        paddingHorizontal: 10,
        paddingVertical: 4,
        borderRadius: ThemeTokens.tagRadius,
        backgroundColor: 'rgba(255, 179, 71, 0.15)',
    },
    pendingText: {
        fontSize: 11,
        fontWeight: '700',
        color: ThemeTokens.accent,
    },
    resultEmpty: {
        alignItems: 'center',
        paddingVertical: 16,
        gap: 8,
    },
    resultIcon: {
        fontSize: 35,
        color: ThemeTokens.textMuted,
    },
    emptyTitle: {
        fontSize: 15,
        fontWeight: '700',
        color: ThemeTokens.text,
    },
    emptyDescription: {
        fontSize: 12,
        lineHeight: 18,
        textAlign: 'center',
        maxWidth: 260,
        color: ThemeTokens.textMuted,
    },
    resultDivider: {
        height: 1,
        backgroundColor: ThemeTokens.cardBorder,
    },
    resultStats: {
        flexDirection: 'row',
        justifyContent: 'space-around',
    },
    resultStat: {
        flex: 1,
        alignItems: 'center',
        gap: 4,
    },
    resultNumber: {
        fontSize: 22,
        fontWeight: '800',
        color: ThemeTokens.text,
    },
    resultLabel: {
        fontSize: 11,
        color: ThemeTokens.textMuted,
    },
    statDivider: {
        width: 1,
        backgroundColor: ThemeTokens.cardBorder,
    },
    disclaimer: {
        fontSize: 11,
        lineHeight: 16,
        textAlign: 'center',
        paddingHorizontal: 8,
        color: ThemeTokens.textMuted,
    },
    detectionDetails: {
        gap: 12,
    },
    resultSummary: {
        alignItems: 'center',
        gap: 3,
        paddingVertical: 6,
    },
    detectionCount: {
        fontSize: 40,
        fontWeight: '800',
        color: ThemeTokens.primary,
        letterSpacing: -1,
    },
    detectionSummaryText: {
        fontSize: 13,
        fontWeight: '600',
        color: ThemeTokens.textMuted,
    },
    detectionListTitle: {
        fontSize: 13,
        fontWeight: '700',
        color: ThemeTokens.text,
    },
    detectionRow: {
        borderWidth: 1,
        borderColor: ThemeTokens.cardBorder,
        borderRadius: 14,
        backgroundColor: ThemeTokens.elevated,
        padding: 14,
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'space-between',
    },
    detectionRowLeft: {
        gap: 3,
    },
    detectionName: {
        fontSize: 13,
        fontWeight: '700',
        color: ThemeTokens.text,
    },
    detectionClass: {
        fontSize: 11,
        color: ThemeTokens.textMuted,
    },
    detectionConfidence: {
        fontSize: 15,
        fontWeight: '800',
        color: ThemeTokens.primary,
    },
    retryButton: {
        paddingHorizontal: 18,
        paddingVertical: 10,
        borderRadius: 20,
        backgroundColor: ThemeTokens.elevated,
        borderWidth: 1,
        borderColor: ThemeTokens.secondaryBorder,
        marginTop: 6,
    },
    retryButtonText: {
        fontSize: 13,
        fontWeight: '700',
        color: ThemeTokens.primary,
    },
    observationCard: {
        borderWidth: 1,
        borderColor: ThemeTokens.cardBorder,
        borderRadius: 14,
        backgroundColor: ThemeTokens.elevated,
        padding: 14,
        gap: 6,
    },
    observationTitle: {
        fontSize: 13,
        fontWeight: '700',
        color: ThemeTokens.text,
        marginBottom: 2,
    },
    observationLine: {
        fontSize: 12,
        lineHeight: 17,
        color: ThemeTokens.textMuted,
    },
    saveReportSection: {
        marginTop: 6,
        marginBottom: 4,
        alignItems: 'center',
        gap: 6,
    },
    saveReportButton: {
        width: '100%',
        height: ThemeTokens.buttonHeight,
        borderRadius: 26,
        alignItems: 'center',
        justifyContent: 'center',
    },
    saveReportButtonActive: {
        backgroundColor: ThemeTokens.primary,
    },
    saveReportButtonSaved: {
        backgroundColor: ThemeTokens.tagBg,
        borderWidth: 1,
        borderColor: ThemeTokens.primary,
    },
    saveReportButtonContent: {
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        gap: 8,
    },
    saveReportButtonIcon: {
        fontSize: 16,
        fontWeight: '800',
    },
    saveReportButtonText: {
        fontSize: 15,
        fontWeight: '700',
        letterSpacing: 0.2,
    },
    saveReportStatusMessage: {
        fontSize: 12,
        fontWeight: '600',
        color: ThemeTokens.primary,
        textAlign: 'center',
    },
    thresholdUsed: {
        fontSize: 11,
        textAlign: 'center',
        color: ThemeTokens.textMuted,
    },
});
