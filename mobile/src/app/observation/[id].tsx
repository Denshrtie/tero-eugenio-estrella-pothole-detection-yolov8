
import { useCallback, useEffect, useState } from 'react';
import {
    ActivityIndicator,
    Alert,
    Image,
    Pressable,
    ScrollView,
    StyleSheet,
    Text,
    View,
} from 'react-native';
import { SafeAreaView, useSafeAreaInsets } from 'react-native-safe-area-context';
import {
    useLocalSearchParams,
    useRouter,
    useFocusEffect,
} from 'expo-router';
import { Ionicons } from '@expo/vector-icons';

import { Spacing, ThemeTokens, Typography } from '@/constants/theme';
import {
    getObservation,
    getObservationImageUrl,
    getObservationAnnotatedImageUrl,
    type Observation,
} from '@/services/observationService';
import {
    getReports,
    saveReport,
} from '@/services/reportService';

type ImageViewMode = 'original' | 'annotated';

const REPORT_PAGE_SIZE = 20;

export default function ObservationDetailsScreen() {
    const { id } = useLocalSearchParams<{ id: string }>();
    const router = useRouter();
    const insets = useSafeAreaInsets();

    const [observation, setObservation] = useState<Observation | null>(null);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);

    const [imageViewMode, setImageViewMode] =
        useState<ImageViewMode>('original');
    const [annotatedImageError, setAnnotatedImageError] = useState(false);

    // Report saving state
    const [isReportSaved, setIsReportSaved] = useState(false);
    const [checkingReportStatus, setCheckingReportStatus] = useState(true);
    const [savingReport, setSavingReport] = useState(false);

    const observationId = Number(id);

    const loadObservation = useCallback(async () => {
        if (!Number.isInteger(observationId) || observationId < 1) {
            setError('Invalid observation ID.');
            setLoading(false);
            return;
        }

        try {
            setLoading(true);
            setError(null);

            const result = await getObservation(observationId);
            setObservation(result);
        } catch (err) {
            setError(
                err instanceof Error
                    ? err.message
                    : 'Unable to load observation details.'
            );
        } finally {
            setLoading(false);
        }
    }, [observationId]);

    useEffect(() => {
        loadObservation();
    }, [loadObservation]);

    // Check whether this observation already exists in Reports.
    const checkReportStatus = useCallback(async () => {
        if (!Number.isInteger(observationId) || observationId < 1) {
            setCheckingReportStatus(false);
            return;
        }

        setCheckingReportStatus(true);

        try {
            let offset = 0;
            let found = false;
            let hasMore = true;

            while (hasMore && !found) {
                const result = await getReports(REPORT_PAGE_SIZE, offset);

                found = result.reports.some(
                    (report) => report.observation_id === observationId
                );

                hasMore = result.has_more;
                offset += result.reports.length;

                if (result.reports.length === 0) {
                    break;
                }
            }

            setIsReportSaved(found);
        } catch (err) {
            console.error('Unable to check report status:', err);
        } finally {
            setCheckingReportStatus(false);
        }
    }, [observationId]);

    // Refresh saved status whenever the user returns to this screen.
    useFocusEffect(
        useCallback(() => {
            let isActive = true;

            const refreshStatus = async () => {
                if (!Number.isInteger(observationId) || observationId < 1) {
                    setCheckingReportStatus(false);
                    return;
                }

                setCheckingReportStatus(true);

                try {
                    let offset = 0;
                    let found = false;
                    let hasMore = true;

                    while (hasMore && !found && isActive) {
                        const result = await getReports(
                            REPORT_PAGE_SIZE,
                            offset
                        );

                        found = result.reports.some(
                            (report) =>
                                report.observation_id === observationId
                        );

                        hasMore = result.has_more;
                        offset += result.reports.length;

                        if (result.reports.length === 0) {
                            break;
                        }
                    }

                    if (isActive) {
                        setIsReportSaved(found);
                    }
                } catch (err) {
                    console.error(
                        'Unable to refresh report status:',
                        err
                    );
                } finally {
                    if (isActive) {
                        setCheckingReportStatus(false);
                    }
                }
            };

            refreshStatus();

            return () => {
                isActive = false;
            };
        }, [observationId])
    );

    const formatDate = (value: string) => {
        const date = new Date(value);

        if (Number.isNaN(date.getTime())) {
            return value;
        }

        return date.toLocaleString(undefined, {
            year: 'numeric',
            month: 'short',
            day: 'numeric',
            hour: 'numeric',
            minute: '2-digit',
        });
    };

    const formatConfidence = (value: number | null) => {
        return value === null
            ? 'N/A'
            : `${(value * 100).toFixed(1)}%`;
    };

    const handleImageModeChange = (mode: ImageViewMode) => {
        setImageViewMode(mode);
        setAnnotatedImageError(false);
    };

    const handleSaveReport = async () => {
        if (!observation) {
            Alert.alert(
                'Unable to Save',
                'Observation details are not available.'
            );
            return;
        }

        if (isReportSaved || savingReport) {
            return;
        }

        try {
            setSavingReport(true);

            const result = await saveReport(observation.id);

            setIsReportSaved(true);

            Alert.alert(
                'Report Saved',
                result.message ||
                'Your observation has been successfully saved to Reports.'
            );
        } catch (err) {
            const message =
                err instanceof Error
                    ? err.message
                    : 'Unable to save this report. Please try again.';

            if (
                message.includes('(409)') ||
                message.includes('409')
            ) {
                setIsReportSaved(true);

                Alert.alert(
                    'Already Saved',
                    'This observation is already in your Reports.'
                );
            } else {
                Alert.alert(
                    'Save Failed',
                    message
                );
            }
        } finally {
            setSavingReport(false);
        }
    };

    const imageUri =
        observation && imageViewMode === 'annotated'
            ? getObservationAnnotatedImageUrl(observation.id)
            : observation
                ? getObservationImageUrl(observation.id)
                : '';

    if (loading) {
        return (
            <SafeAreaView style={styles.screen}>
                <View style={styles.centerContainer}>
                    <ActivityIndicator size="large" color={ThemeTokens.primary} />
                    <Text style={[styles.mutedText, Typography.body]}>
                        Loading observation details...
                    </Text>
                </View>
            </SafeAreaView>
        );
    }

    if (error || !observation) {
        return (
            <SafeAreaView style={styles.screen}>
                <View style={styles.centerContainer}>
                    <Ionicons
                        name="alert-circle-outline"
                        size={40}
                        color={ThemeTokens.destructive}
                    />
                    <Text style={[styles.errorTitle, Typography.headingSemiBold]}>
                        Unable to load observation
                    </Text>

                    <Text style={[styles.mutedText, Typography.body]}>
                        {error ?? 'Observation not found.'}
                    </Text>

                    <Pressable
                        style={styles.primaryButton}
                        onPress={loadObservation}
                    >
                        <Text style={[styles.primaryButtonText, Typography.headingSemiBold]}>
                            Try again
                        </Text>
                    </Pressable>

                    <Pressable
                        style={styles.backButtonOutline}
                        onPress={() => router.back()}
                    >
                        <Text style={[styles.backButtonOutlineText, Typography.headingSemiBold]}>
                            Go back
                        </Text>
                    </Pressable>
                </View>
            </SafeAreaView>
        );
    }

    return (
        <SafeAreaView style={styles.screen}>
            <ScrollView
                contentContainerStyle={[
                    styles.content,
                    { paddingBottom: insets.bottom + 95 },
                ]}
                showsVerticalScrollIndicator={false}
            >
                {/* Header: Back button + Title + Formatted date subtitle (No Observation #N) */}
                <View style={styles.header}>
                    <Pressable
                        onPress={() => router.back()}
                        style={styles.backButton}
                    >
                        <Ionicons
                            name="chevron-back"
                            size={18}
                            color={ThemeTokens.primary}
                        />
                        <Text style={[styles.backButtonText, Typography.bodySemiBold]}>
                            Back
                        </Text>
                    </Pressable>

                    <Text style={[styles.headerTitle, Typography.heading]}>
                        Observation Details
                    </Text>

                    <Text style={[styles.headerSubtitle, Typography.body]}>
                        {formatDate(observation.observed_at)}
                    </Text>
                </View>

                {/* Observation Image Section */}
                <View style={styles.section}>
                    <Text style={[styles.sectionTitle, Typography.headingSemiBold]}>
                        Observation Image
                    </Text>

                    <View style={styles.imageModeSelector}>
                        <Pressable
                            style={[
                                styles.imageModeButton,
                                imageViewMode === 'original' &&
                                styles.imageModeButtonActive,
                            ]}
                            onPress={() => handleImageModeChange('original')}
                            accessibilityRole="button"
                            accessibilityState={{
                                selected: imageViewMode === 'original',
                            }}
                        >
                            <Text
                                style={[
                                    styles.imageModeButtonText,
                                    imageViewMode === 'original' &&
                                    styles.imageModeButtonTextActive,
                                    Typography.bodySemiBold,
                                ]}
                            >
                                Original
                            </Text>
                        </Pressable>

                        <Pressable
                            style={[
                                styles.imageModeButton,
                                imageViewMode === 'annotated' &&
                                styles.imageModeButtonActive,
                            ]}
                            onPress={() => handleImageModeChange('annotated')}
                            accessibilityRole="button"
                            accessibilityState={{
                                selected: imageViewMode === 'annotated',
                            }}
                        >
                            <Text
                                style={[
                                    styles.imageModeButtonText,
                                    imageViewMode === 'annotated' &&
                                    styles.imageModeButtonTextActive,
                                    Typography.bodySemiBold,
                                ]}
                            >
                                With Bounding Boxes
                            </Text>
                        </Pressable>
                    </View>

                    <View style={styles.imageContainer}>
                        {imageViewMode === 'annotated' &&
                            annotatedImageError ? (
                            <View style={styles.imageErrorContainer}>
                                <Text style={[styles.imageErrorText, Typography.body]}>
                                    Unable to load the annotated image.
                                </Text>
                                <Pressable
                                    onPress={() => setAnnotatedImageError(false)}
                                    style={styles.retryImageButton}
                                >
                                    <Text style={[styles.retryImageButtonText, Typography.bodySemiBold]}>
                                        Try again
                                    </Text>
                                </Pressable>
                            </View>
                        ) : (
                            <Image
                                key={`${observation.id}-${imageViewMode}`}
                                source={{ uri: imageUri }}
                                style={styles.observationImage}
                                resizeMode="contain"
                                onError={() => {
                                    if (imageViewMode === 'annotated') {
                                        setAnnotatedImageError(true);
                                    }
                                }}
                            />
                        )}
                    </View>

                    <Text style={[styles.imageHint, Typography.body]}>
                        {imageViewMode === 'original'
                            ? 'Showing the original captured road image.'
                            : 'Showing the image with YOLOv8 detection annotations.'}
                    </Text>
                </View>

                {/* Save to Reports Section */}
                <View style={styles.section}>
                    <Text style={[styles.sectionTitle, Typography.headingSemiBold]}>
                        Save Report
                    </Text>

                    <Text style={[styles.reportDescription, Typography.body]}>
                        Save this observation to your Reports so you can
                        easily review its detection results later.
                    </Text>

                    <Pressable
                        style={[
                            styles.saveReportButton,
                            isReportSaved && styles.savedReportButton,
                            (savingReport || checkingReportStatus) &&
                            styles.savingReportButton,
                        ]}
                        onPress={handleSaveReport}
                        disabled={
                            isReportSaved ||
                            savingReport ||
                            checkingReportStatus
                        }
                        accessibilityRole="button"
                        accessibilityState={{
                            disabled:
                                isReportSaved ||
                                savingReport ||
                                checkingReportStatus,
                        }}
                    >
                        {savingReport || checkingReportStatus ? (
                            <>
                                <ActivityIndicator
                                    size="small"
                                    color={ThemeTokens.primaryDark}
                                />
                                <Text style={[styles.saveReportButtonText, Typography.headingSemiBold]}>
                                    {savingReport
                                        ? 'Saving...'
                                        : 'Checking report status...'}
                                </Text>
                            </>
                        ) : (
                            <>
                                <Ionicons
                                    name={isReportSaved ? 'checkmark-circle' : 'bookmark-outline'}
                                    size={18}
                                    color={isReportSaved ? ThemeTokens.primary : ThemeTokens.primaryDark}
                                />
                                <Text
                                    style={[
                                        styles.saveReportButtonText,
                                        isReportSaved && styles.savedReportButtonText,
                                        Typography.headingSemiBold,
                                    ]}
                                >
                                    {isReportSaved
                                        ? 'Saved to Reports'
                                        : 'Save to Reports'}
                                </Text>
                            </>
                        )}
                    </Pressable>

                    {isReportSaved && (
                        <Text style={[styles.savedReportHint, Typography.body]}>
                            This observation is already saved in Reports.
                        </Text>
                    )}
                </View>

                {/* Detection Summary Section */}
                <View style={styles.section}>
                    <Text style={[styles.sectionTitle, Typography.headingSemiBold]}>
                        Detection Summary
                    </Text>

                    <View style={styles.summaryRow}>
                        <View style={styles.summaryCard}>
                            <Text style={[styles.summaryValue, Typography.heading]}>
                                {observation.pothole_count}
                            </Text>
                            <Text style={[styles.summaryLabel, Typography.body]}>
                                Potholes detected
                            </Text>
                        </View>

                        <View style={styles.summaryCard}>
                            <Text
                                style={[
                                    styles.summaryValue,
                                    { color: ThemeTokens.primary },
                                    Typography.heading,
                                ]}
                            >
                                {formatConfidence(
                                    observation.average_confidence
                                )}
                            </Text>
                            <Text style={[styles.summaryLabel, Typography.body]}>
                                Average confidence
                            </Text>
                        </View>
                    </View>

                    <InfoRow
                        label="Confidence threshold"
                        value={formatConfidence(
                            observation.confidence_threshold
                        )}
                    />

                    <InfoRow
                        label="Image dimensions"
                        value={`${observation.image_width} × ${observation.image_height}`}
                    />
                </View>

                {/* Observation Information Section */}
                <View style={styles.section}>
                    <Text style={[styles.sectionTitle, Typography.headingSemiBold]}>
                        Observation Information
                    </Text>

                    <InfoRow
                        label="Date and time"
                        value={formatDate(observation.observed_at)}
                    />

                    <InfoRow
                        label="Recorded on server"
                        value={formatDate(observation.created_at)}
                    />

                    <InfoRow
                        label="Source"
                        value={
                            observation.source === 'camera'
                                ? 'Camera'
                                : 'Gallery'
                        }
                    />

                    <InfoRow
                        label="Image filename"
                        value={observation.image_filename}
                    />
                </View>

                {/* GPS Information Section */}
                <View style={styles.section}>
                    <Text style={[styles.sectionTitle, Typography.headingSemiBold]}>
                        GPS Information
                    </Text>

                    <InfoRow
                        label="Location status"
                        value={observation.location_status}
                    />

                    <InfoRow
                        label="Latitude"
                        value={
                            observation.latitude !== null
                                ? String(observation.latitude)
                                : 'Not available'
                        }
                    />

                    <InfoRow
                        label="Longitude"
                        value={
                            observation.longitude !== null
                                ? String(observation.longitude)
                                : 'Not available'
                        }
                    />

                    <InfoRow
                        label="GPS accuracy"
                        value={
                            observation.gps_accuracy !== null
                                ? `±${observation.gps_accuracy.toFixed(2)} meters`
                                : 'Not available'
                        }
                    />
                </View>

                {/* Individual Detections Section */}
                <View style={styles.section}>
                    <Text style={[styles.sectionTitle, Typography.headingSemiBold]}>
                        Individual Detections
                    </Text>

                    {observation.detections.length === 0 ? (
                        <Text style={[styles.mutedText, Typography.body]}>
                            No potholes were detected in this image.
                        </Text>
                    ) : (
                        observation.detections.map((detection, index) => (
                            <View
                                key={`${observation.id}-${index}`}
                                style={styles.detectionCard}
                            >
                                <View style={styles.detectionTopRow}>
                                    <Text style={[styles.detectionTitle, Typography.headingSemiBold]}>
                                        Detection {index + 1}: {detection.label}
                                    </Text>
                                    <View style={styles.confidenceTag}>
                                        <Text style={[styles.confidenceTagText, Typography.bodySemiBold]}>
                                            {formatConfidence(detection.confidence)}
                                        </Text>
                                    </View>
                                </View>

                                <Text style={[styles.boundingBoxTitle, Typography.bodySemiBold]}>
                                    Bounding box
                                </Text>

                                <Text style={[styles.boundingBoxText, Typography.body]}>
                                    X1: {detection.bounding_box.x1}  •  Y1: {detection.bounding_box.y1}
                                    {'\n'}
                                    X2: {detection.bounding_box.x2}  •  Y2: {detection.bounding_box.y2}
                                </Text>
                            </View>
                        ))
                    )}
                </View>
            </ScrollView>
        </SafeAreaView>
    );
}

function InfoRow({
    label,
    value,
}: {
    label: string;
    value: string;
}) {
    return (
        <View style={styles.infoRow}>
            <Text style={[styles.infoLabel, Typography.body]}>{label}</Text>
            <Text style={[styles.infoValue, Typography.bodySemiBold]}>{value}</Text>
        </View>
    );
}

const styles = StyleSheet.create({
    screen: {
        flex: 1,
        backgroundColor: ThemeTokens.background,
    },
    content: {
        padding: Spacing.four,
        paddingBottom: Spacing.six,
    },
    header: {
        marginBottom: Spacing.four,
        marginTop: Spacing.two,
    },
    backButton: {
        flexDirection: 'row',
        alignItems: 'center',
        alignSelf: 'flex-start',
        paddingVertical: Spacing.two,
        paddingHorizontal: Spacing.two,
        marginBottom: Spacing.two,
        borderRadius: 12,
        backgroundColor: ThemeTokens.elevated,
        borderWidth: 1,
        borderColor: ThemeTokens.secondaryBorder,
        gap: 4,
    },
    backButtonText: {
        color: ThemeTokens.primary,
        fontSize: 13,
    },
    headerTitle: {
        fontSize: 26,
        color: ThemeTokens.text,
        letterSpacing: -0.5,
    },
    headerSubtitle: {
        fontSize: 13,
        color: ThemeTokens.textMuted,
        marginTop: 4,
    },
    centerContainer: {
        flex: 1,
        justifyContent: 'center',
        alignItems: 'center',
        padding: Spacing.four,
        gap: Spacing.three,
    },
    section: {
        backgroundColor: ThemeTokens.card,
        borderRadius: ThemeTokens.cardRadius,
        padding: Spacing.four,
        marginBottom: Spacing.three,
        borderWidth: 1,
        borderColor: ThemeTokens.cardBorder,
    },
    sectionTitle: {
        fontSize: 17,
        color: ThemeTokens.text,
        marginBottom: Spacing.three,
    },
    imageModeSelector: {
        flexDirection: 'row',
        backgroundColor: ThemeTokens.elevated,
        borderRadius: 14,
        padding: 4,
        marginBottom: Spacing.three,
        borderWidth: 1,
        borderColor: ThemeTokens.secondaryBorder,
        gap: 4,
    },
    imageModeButton: {
        flex: 1,
        height: 40,
        borderRadius: 10,
        alignItems: 'center',
        justifyContent: 'center',
    },
    imageModeButtonActive: {
        backgroundColor: ThemeTokens.primary,
    },
    imageModeButtonText: {
        fontSize: 12,
        color: ThemeTokens.textMuted,
    },
    imageModeButtonTextActive: {
        color: ThemeTokens.primaryDark,
    },
    imageContainer: {
        width: '100%',
        height: 280,
        backgroundColor: ThemeTokens.elevated,
        borderRadius: 18,
        overflow: 'hidden',
        justifyContent: 'center',
        alignItems: 'center',
        marginBottom: Spacing.two,
        borderWidth: 1,
        borderColor: ThemeTokens.secondaryBorder,
    },
    observationImage: {
        width: '100%',
        height: '100%',
    },
    imageHint: {
        fontSize: 12,
        color: ThemeTokens.textMuted,
        marginTop: 4,
    },
    imageErrorContainer: {
        flex: 1,
        justifyContent: 'center',
        alignItems: 'center',
        padding: Spacing.three,
        gap: Spacing.two,
    },
    imageErrorText: {
        fontSize: 13,
        color: ThemeTokens.destructive,
        textAlign: 'center',
    },
    retryImageButton: {
        backgroundColor: ThemeTokens.elevated,
        borderWidth: 1,
        borderColor: ThemeTokens.secondaryBorder,
        paddingHorizontal: Spacing.three,
        paddingVertical: Spacing.two,
        borderRadius: 10,
    },
    retryImageButtonText: {
        color: ThemeTokens.primary,
        fontSize: 12,
    },
    reportDescription: {
        fontSize: 13,
        lineHeight: 20,
        color: ThemeTokens.textMuted,
        marginBottom: Spacing.three,
    },
    saveReportButton: {
        height: ThemeTokens.buttonHeight,
        backgroundColor: ThemeTokens.primary,
        borderRadius: ThemeTokens.buttonHeight / 2,
        paddingHorizontal: Spacing.four,
        flexDirection: 'row',
        justifyContent: 'center',
        alignItems: 'center',
        gap: Spacing.two,
        width: '100%',
    },
    savedReportButton: {
        backgroundColor: ThemeTokens.tagBg,
        borderWidth: 1,
        borderColor: ThemeTokens.primary,
    },
    savingReportButton: {
        opacity: 0.75,
    },
    saveReportButtonText: {
        color: ThemeTokens.primaryDark,
        fontSize: 15,
    },
    savedReportButtonText: {
        color: ThemeTokens.primary,
    },
    savedReportHint: {
        fontSize: 12,
        color: ThemeTokens.textMuted,
        marginTop: Spacing.two,
        textAlign: 'center',
    },
    summaryRow: {
        flexDirection: 'row',
        gap: Spacing.two,
        marginBottom: Spacing.three,
    },
    summaryCard: {
        flex: 1,
        padding: Spacing.three,
        backgroundColor: ThemeTokens.elevated,
        borderRadius: 16,
        borderWidth: 1,
        borderColor: ThemeTokens.secondaryBorder,
    },
    summaryValue: {
        fontSize: 24,
        color: ThemeTokens.text,
    },
    summaryLabel: {
        fontSize: 12,
        color: ThemeTokens.textMuted,
        marginTop: 4,
    },
    infoRow: {
        paddingVertical: Spacing.two,
        borderBottomWidth: 1,
        borderBottomColor: 'rgba(255, 255, 255, 0.06)',
        flexDirection: 'row',
        justifyContent: 'space-between',
        alignItems: 'flex-start',
        gap: 12,
    },
    infoLabel: {
        fontSize: 12,
        color: ThemeTokens.textMuted,
        flexShrink: 0,
    },
    infoValue: {
        fontSize: 13,
        color: ThemeTokens.text,
        flex: 1,
        flexShrink: 1,
        textAlign: 'right',
    },
    detectionCard: {
        backgroundColor: ThemeTokens.elevated,
        padding: Spacing.three,
        borderRadius: 16,
        marginBottom: Spacing.two,
        borderWidth: 1,
        borderColor: ThemeTokens.secondaryBorder,
    },
    detectionTopRow: {
        flexDirection: 'row',
        justifyContent: 'space-between',
        alignItems: 'center',
        marginBottom: Spacing.two,
    },
    detectionTitle: {
        fontSize: 14,
        color: ThemeTokens.text,
    },
    confidenceTag: {
        backgroundColor: ThemeTokens.tagBg,
        paddingHorizontal: 8,
        paddingVertical: 3,
        borderRadius: ThemeTokens.tagRadius,
    },
    confidenceTagText: {
        fontSize: 11,
        color: ThemeTokens.tagText,
    },
    boundingBoxTitle: {
        fontSize: 12,
        color: ThemeTokens.textMuted,
        marginTop: Spacing.one,
        marginBottom: 2,
    },
    boundingBoxText: {
        fontSize: 12,
        lineHeight: 18,
        color: ThemeTokens.textMuted,
    },
    mutedText: {
        fontSize: 14,
        color: ThemeTokens.textMuted,
        textAlign: 'center',
    },
    errorTitle: {
        fontSize: 18,
        color: ThemeTokens.destructive,
    },
    primaryButton: {
        height: ThemeTokens.buttonHeight,
        backgroundColor: ThemeTokens.primary,
        paddingHorizontal: Spacing.four,
        borderRadius: ThemeTokens.buttonHeight / 2,
        alignItems: 'center',
        justifyContent: 'center',
        minWidth: 160,
    },
    primaryButtonText: {
        color: ThemeTokens.primaryDark,
        fontSize: 14,
    },
    backButtonOutline: {
        height: 44,
        paddingHorizontal: Spacing.four,
        borderRadius: 22,
        borderWidth: 1,
        borderColor: ThemeTokens.secondaryBorder,
        backgroundColor: ThemeTokens.elevated,
        alignItems: 'center',
        justifyContent: 'center',
    },
    backButtonOutlineText: {
        color: ThemeTokens.textMuted,
        fontSize: 13,
    },
});
