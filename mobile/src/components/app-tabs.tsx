import type { ComponentProps } from 'react';
import {
  Tabs,
  TabList,
  TabTrigger,
  TabSlot,
  TabTriggerSlotProps,
  TabListProps,
} from 'expo-router/ui';
import {
  Pressable,
  useColorScheme,
  View,
  Text,
  StyleSheet,
} from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { Ionicons } from '@expo/vector-icons';

import { ThemeTokens, Typography } from '@/constants/theme';

type IoniconName = ComponentProps<typeof Ionicons>['name'];

export default function AppTabs() {
  return (
    <Tabs style={styles.tabs}>
      <TabSlot style={styles.tabSlot} />

      <TabList asChild>
        <CustomTabList>
          <TabTrigger name="home" href="/" asChild>
            <TabButton icon="home-outline">
              Home
            </TabButton>
          </TabTrigger>

          <TabTrigger name="detect" href="/detect" asChild>
            <TabButton icon="camera-outline">
              Detect
            </TabButton>
          </TabTrigger>

          <TabTrigger name="map" href="/map" asChild>
            <TabButton icon="map-outline">
              Map
            </TabButton>
          </TabTrigger>

          <TabTrigger name="reports" href="/reports" asChild>
            <TabButton icon="document-text-outline">
              Reports
            </TabButton>
          </TabTrigger>

          <TabTrigger name="history" href="/history" asChild>
            <TabButton icon="time-outline">
              History
            </TabButton>
          </TabTrigger>
        </CustomTabList>
      </TabList>
    </Tabs>
  );
}

export function TabButton({
  children,
  isFocused,
  icon,
  ...props
}: TabTriggerSlotProps & { icon: IoniconName }) {
  const color = isFocused ? ThemeTokens.primary : ThemeTokens.textMuted;

  return (
    <Pressable
      {...props}
      ref={undefined}
      accessibilityRole="tab"
      accessibilityLabel={typeof children === 'string' ? children : undefined}
      accessibilityState={{ selected: isFocused }}
      style={({ pressed }) => [
        styles.tabButton,
        pressed && styles.pressed,
      ]}
    >
      <View
        style={[
          styles.tabButtonInner,
          isFocused ? styles.tabButtonInnerActive : styles.tabButtonInnerInactive,
        ]}
      >
        <Ionicons
          name={icon}
          size={22}
          color={color}
        />

        <Text
          style={[
            styles.tabLabel,
            Typography.bodySemiBold,
            { color },
          ]}
          numberOfLines={1}
          allowFontScaling={false}
        >
          {children}
        </Text>
      </View>
    </Pressable>
  );
}

export function CustomTabList(props: TabListProps) {
  const insets = useSafeAreaInsets();

  return (
    <View
      {...props}
      style={[
        props.style,
        styles.tabListContainer,
        {
          paddingBottom: Math.max(insets.bottom, 8),
        },
      ]}
    >
      {props.children}
    </View>
  );
}

const styles = StyleSheet.create({
  tabs: {
    flex: 1,
  },
  tabSlot: {
    flex: 1,
  },
  tabListContainer: {
    position: 'absolute',
    left: 0,
    right: 0,
    bottom: 0,
    zIndex: 10,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-around',
    paddingHorizontal: 8,
    paddingTop: 8,
    backgroundColor: ThemeTokens.card,
    borderRadius: 0,
    borderTopWidth: 1,
    borderTopColor: ThemeTokens.cardBorder,
  },
  tabButton: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
  },
  tabButtonInner: {
    alignItems: 'center',
    justifyContent: 'center',
    borderRadius: 18,
    paddingVertical: 6,
    paddingHorizontal: 4,
    width: '100%',
  },
  tabButtonInnerActive: {
    backgroundColor: ThemeTokens.tagBg,
  },
  tabButtonInnerInactive: {
    backgroundColor: 'transparent',
  },
  tabLabel: {
    fontSize: 9.5,
    marginTop: 3,
    letterSpacing: 0,
  },
  pressed: {
    opacity: 0.8,
  },
});
