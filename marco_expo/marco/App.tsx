import React, { useState } from "react";
import { File } from "expo-file-system";
import { fetch } from "expo/fetch";
import {
  View,
  Text,
  Image,
  TouchableOpacity,
  StyleSheet,
  SafeAreaView,
  ScrollView,
  Alert,
  ActivityIndicator,
  StatusBar as RNStatusBar,
} from "react-native";
import * as ImagePicker from "expo-image-picker";
import { StatusBar } from "expo-status-bar";

type Stage = "choose" | "preview" | "ready";
type PhotoSource = "camera" | "gallery";
const API_URL = "http://172.26.172.192:8000";

const COLORS = {
  navy: "#17375E",
  blue: "#3B82F6",
  sky: "#EAF5FF",
  white: "#FFFFFF",
  muted: "#7289A4",
  yellow: "#FFCB55",
  green: "#25B899",
  border: "#DCEBFA",
};

export default function App() {
  const [photo, setPhoto] = useState<string | null>(null);
  const [stage, setStage] = useState<Stage>("choose");
  const [source, setSource] = useState<PhotoSource>("camera");
  const [busy, setBusy] = useState(false);

  const takePhoto = async () => {
    try {
      const permission =
        await ImagePicker.requestCameraPermissionsAsync();

      if (!permission.granted) {
        Alert.alert(
          "Camera permission needed",
          "Marco needs camera access to take your picture."
        );
        return;
      }

      const result = await ImagePicker.launchCameraAsync({
        mediaTypes: ["images"],
        allowsEditing: false,
        quality: 0.9,
      });

      if (!result.canceled && result.assets.length > 0) {
        setPhoto(result.assets[0].uri);
        setSource("camera");
        setStage("preview");
      }
    } catch (error) {
      Alert.alert("Oops!", "The camera couldn't open. Try again!");
    }
  };

  const uploadPhoto = async () => {
    try {
      const result = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: ["images"],
        allowsEditing: false,
        quality: 0.9,
      });

      if (!result.canceled && result.assets.length > 0) {
        setPhoto(result.assets[0].uri);
        setSource("gallery");
        setStage("preview");
      }
    } catch (error) {
      Alert.alert("Oops!", "Couldn't open your photos. Try again!");
    }
  };

  const retakePhoto = () => {
    if (source === "camera") {
      takePhoto();
    } else {
      uploadPhoto();
    }
  };

  const confirmPhoto = () => {
    if (!photo) return;
    setStage("ready");
  };

  
const startGame = async () => {
  if (!photo || busy) return;

  setBusy(true);

  try {
    // Convert the selected photo URI into an actual File.
    const imageFile = new File(photo);

    // Create a multipart request for FastAPI.
    const formData = new FormData();
    formData.append("file", imageFile);

    // Upload to the Jetson backend.
    const response = await fetch(`${API_URL}/upload-photo`, {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(
        `Upload failed (${response.status}): ${errorText}`
      );
    }

    const data = await response.json();

    if (data.success !== true) {
      throw new Error("Backend did not confirm upload");
    }

    Alert.alert(
      "Photo uploaded!",
      "Marco has received your photo and is ready to play!"
    );

  } catch (error) {
    console.error("Upload error:", error);

    Alert.alert(
      "Upload failed",
      "Could not send your photo to Marco. Please try again."
    );

  } finally {
    setBusy(false);
  }
};


  const startOver = () => {
    setPhoto(null);
    setStage("choose");
  };

  const StepIndicator = () => {
    const currentStep =
      stage === "choose" ? 1 : stage === "preview" ? 2 : 3;

    return (
      <View style={styles.steps}>
        {[1, 2, 3].map((step, index) => (
          <React.Fragment key={step}>
            <View
              style={[
                styles.stepCircle,
                step <= currentStep && styles.stepActive,
              ]}
            >
              <Text
                style={[
                  styles.stepNumber,
                  step <= currentStep && styles.stepNumberActive,
                ]}
              >
                {step < currentStep ? "✓" : step}
              </Text>
            </View>
            {index < 2 && (
              <View
                style={[
                  styles.stepLine,
                  step < currentStep && styles.stepLineActive,
                ]}
              />
            )}
          </React.Fragment>
        ))}
      </View>
    );
  };

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar style="dark" />

      <ScrollView
        contentContainerStyle={styles.content}
        showsVerticalScrollIndicator={false}
      >
        {/* Decorative bubbles */}
        <View style={styles.bubbleOne} />
        <View style={styles.bubbleTwo} />
        <View style={styles.bubbleThree} />

        {/* Header */}
        <View style={styles.header}>
          <View style={styles.brandRow}>
            <View style={styles.logoIcon}>
              <Text style={styles.robot}>🤖</Text>
            </View>

            <View>
              <Text style={styles.logo}>MARCO!</Text>
              <Text style={styles.tagline}>
                YOUR HIDE-AND-SEEK BUDDY
              </Text>
            </View>
          </View>

          <View style={styles.adventurePill}>
            <Text style={styles.adventureText}>
              ✨ LET'S GET READY TO PLAY
            </Text>
          </View>
        </View>

        <StepIndicator />

        {/* ================= CHOOSE ================= */}
        {stage === "choose" && (
          <View style={styles.card}>
            <View style={styles.illustration}>
              <Text style={styles.heroEmoji}>📸</Text>
              <View style={styles.sparkleTop}>
                <Text style={styles.sparkle}>✨</Text>
              </View>
              <View style={styles.sparkleBottom}>
                <Text style={styles.sparkle}>⭐</Text>
              </View>
            </View>

            <Text style={styles.heading}>
              Hey there, superstar!
            </Text>

            <Text style={styles.description}>
              Before we play, Marco needs to know
              what you look like!
              {"\n"}
              Let's get your best smile.
            </Text>

            <Text style={styles.sectionLabel}>
              HOW WOULD YOU LIKE TO ADD YOUR PHOTO?
            </Text>

            <TouchableOpacity
              style={styles.cameraButton}
              onPress={takePhoto}
              activeOpacity={0.85}
            >
              <View style={styles.buttonIcon}>
                <Text style={styles.buttonEmoji}>📷</Text>
              </View>

              <View style={styles.buttonContent}>
                <Text style={styles.cameraTitle}>
                  Take a selfie!
                </Text>
                <Text style={styles.cameraSubtitle}>
                  Say cheese and strike a pose
                </Text>
              </View>

              <Text style={styles.cameraArrow}>➜</Text>
            </TouchableOpacity>

            <TouchableOpacity
              style={styles.galleryButton}
              onPress={uploadPhoto}
              activeOpacity={0.85}
            >
              <View style={styles.galleryIcon}>
                <Text style={styles.buttonEmoji}>🖼️</Text>
              </View>

              <View style={styles.buttonContent}>
                <Text style={styles.galleryTitle}>
                  Choose a photo
                </Text>
                <Text style={styles.gallerySubtitle}>
                  Pick one from your gallery
                </Text>
              </View>

              <Text style={styles.galleryArrow}>➜</Text>
            </TouchableOpacity>

            <View style={styles.tipBox}>
              <Text style={styles.tipEmoji}>💡</Text>
              <Text style={styles.tipText}>
                <Text style={styles.tipBold}>Marco's tip: </Text>
                Make sure your face is clear and
                there's plenty of light!
              </Text>
            </View>
          </View>
        )}

        {/* ================= PREVIEW ================= */}
        {stage === "preview" && photo && (
          <View style={styles.card}>
            <View style={styles.previewBadge}>
              <Text style={styles.previewBadgeText}>
                ✨ PHOTO CHECK
              </Text>
            </View>

            <Text style={styles.heading}>
              Looking good!
            </Text>

            <Text style={styles.description}>
              Does this look good?
              {"\n"}
              Make sure we can see your face!
            </Text>

            <View style={styles.photoFrame}>
              <Image
                source={{ uri: photo }}
                style={styles.photo}
                resizeMode="contain"
              />

              <View style={styles.photoTag}>
                <Text style={styles.photoTagText}>
                  📸 YOUR PHOTO
                </Text>
              </View>
            </View>

            <View style={styles.photoAdvice}>
              <Text style={styles.adviceEmoji}>👀</Text>
              <Text style={styles.adviceText}>
                Can you see your whole face clearly?
                Perfect — Marco will recognise you!
              </Text>
            </View>

            <TouchableOpacity
              style={styles.primaryButton}
              onPress={confirmPhoto}
              activeOpacity={0.85}
            >
              <Text style={styles.primaryButtonText}>
                ✓ Yes, that's me!
              </Text>
            </TouchableOpacity>

            <TouchableOpacity
              style={styles.secondaryButton}
              onPress={retakePhoto}
              activeOpacity={0.85}
            >
              <Text style={styles.secondaryButtonText}>
                ↻ {source === "camera" ? "Retake photo" : "Choose another"}
              </Text>
            </TouchableOpacity>

            <TouchableOpacity
              onPress={startOver}
              style={styles.backButton}
            >
              <Text style={styles.backText}>
                ← Back to options
              </Text>
            </TouchableOpacity>
          </View>
        )}

        {/* ================= READY ================= */}
        {stage === "ready" && photo && (
          <View style={styles.card}>
            <View style={styles.successCircle}>
              <Text style={styles.successEmoji}>🎉</Text>
            </View>

            <Text style={styles.heading}>
              You're all set!
            </Text>

            <Text style={styles.description}>
              Awesome! Marco has your photo.
              {"\n"}
              Now it's time for the fun part!
            </Text>

            <View style={styles.readyPhotoWrapper}>
              <Image
                source={{ uri: photo }}
                style={styles.readyPhoto}
                resizeMode="cover"
              />

              <View style={styles.checkBadge}>
                <Text style={styles.checkBadgeText}>✓</Text>
              </View>
            </View>

            <View style={styles.readyStatus}>
              <View style={styles.greenDot} />
              <Text style={styles.readyStatusText}>
                PHOTO CONFIRMED!
              </Text>
            </View>

            <View style={styles.gameInfo}>
              <Text style={styles.gameInfoEmoji}>🙈</Text>
              <View style={styles.gameInfoContent}>
                <Text style={styles.gameInfoTitle}>
                  Ready or not...
                </Text>
                <Text style={styles.gameInfoText}>
                  Find your hiding spot! Marco
                  is getting ready to seek.
                </Text>
              </View>
            </View>

            <TouchableOpacity
              style={[
                styles.startButton,
                busy && styles.disabledButton,
              ]}
              onPress={startGame}
              disabled={busy}
              activeOpacity={0.85}
            >
              {busy ? (
                <ActivityIndicator color={COLORS.navy} />
              ) : (
                <Text style={styles.startButtonText}>
                  LET'S PLAY! 🚀
                </Text>
              )}
            </TouchableOpacity>

            <TouchableOpacity
              style={styles.backButton}
              onPress={() => setStage("preview")}
            >
              <Text style={styles.backText}>
                ← Change my photo
              </Text>
            </TouchableOpacity>
          </View>
        )}

        {/* Footer */}
        <View style={styles.footerArea}>
          <Text style={styles.footerEmoji}>
            🌈 ⭐ 🎮
          </Text>

          <Text style={styles.footerSlogan}>
            Every adventure starts with a smile!
          </Text>

          <Text style={styles.footer}>
            MADE WITH ♥ BY TEAM JAFFA
          </Text>
        </View>
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: COLORS.sky,
    paddingTop: RNStatusBar.currentHeight ?? 0,
  },

  content: {
    flexGrow: 1,
    paddingHorizontal: 22,
    paddingTop: 28,
    paddingBottom: 35,
    overflow: "hidden",
  },

  bubbleOne: {
    position: "absolute",
    width: 240,
    height: 240,
    borderRadius: 120,
    backgroundColor: "#D9ECFF",
    top: -115,
    right: -90,
  },

  bubbleTwo: {
    position: "absolute",
    width: 130,
    height: 130,
    borderRadius: 65,
    backgroundColor: "#FFF2D2",
    top: 350,
    left: -90,
  },

  bubbleThree: {
    position: "absolute",
    width: 90,
    height: 90,
    borderRadius: 45,
    backgroundColor: "#D7F5EE",
    bottom: 70,
    right: -35,
  },

  header: {
    alignItems: "center",
    marginBottom: 24,
  },

  brandRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 12,
  },

  logoIcon: {
    width: 64,
    height: 64,
    backgroundColor: COLORS.white,
    borderRadius: 22,
    alignItems: "center",
    justifyContent: "center",
    borderWidth: 2,
    borderColor: COLORS.border,
    transform: [{ rotate: "-6deg" }],
  },

  robot: {
    fontSize: 39,
  },

  logo: {
    fontSize: 35,
    fontWeight: "900",
    color: COLORS.navy,
    letterSpacing: 1,
  },

  tagline: {
    fontSize: 9,
    letterSpacing: 1.5,
    color: COLORS.muted,
    fontWeight: "900",
    marginTop: 2,
  },

  adventurePill: {
    marginTop: 21,
    backgroundColor: "#D9E9FF",
    paddingHorizontal: 16,
    paddingVertical: 9,
    borderRadius: 25,
  },

  adventureText: {
    fontSize: 10,
    letterSpacing: 1.1,
    fontWeight: "900",
    color: COLORS.blue,
  },

  steps: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    marginBottom: 24,
  },

  stepCircle: {
    width: 32,
    height: 32,
    borderRadius: 16,
    backgroundColor: "#D5E3F1",
    alignItems: "center",
    justifyContent: "center",
  },

  stepActive: {
    backgroundColor: COLORS.blue,
  },

  stepNumber: {
    fontSize: 13,
    fontWeight: "900",
    color: "#8299AF",
  },

  stepNumberActive: {
    color: COLORS.white,
  },

  stepLine: {
    height: 3,
    width: 65,
    backgroundColor: "#D5E3F1",
    marginHorizontal: 7,
    borderRadius: 2,
  },

  stepLineActive: {
    backgroundColor: COLORS.blue,
  },

  card: {
    backgroundColor: COLORS.white,
    borderRadius: 30,
    padding: 23,
    borderWidth: 1,
    borderColor: COLORS.border,
    shadowColor: "#749FC9",
    shadowOffset: { width: 0, height: 9 },
    shadowOpacity: 0.12,
    shadowRadius: 18,
    elevation: 5,
    alignItems: "center",
  },

  illustration: {
    height: 118,
    width: 118,
    borderRadius: 40,
    backgroundColor: "#EAF5FF",
    alignItems: "center",
    justifyContent: "center",
    marginBottom: 20,
    transform: [{ rotate: "-5deg" }],
  },

  heroEmoji: {
    fontSize: 65,
  },

  sparkleTop: {
    position: "absolute",
    top: -6,
    right: -14,
  },

  sparkleBottom: {
    position: "absolute",
    bottom: -5,
    left: -15,
  },

  sparkle: {
    fontSize: 28,
  },

  heading: {
    fontSize: 27,
    color: COLORS.navy,
    fontWeight: "900",
    textAlign: "center",
    letterSpacing: -0.6,
  },

  description: {
    fontSize: 14,
    lineHeight: 23,
    color: COLORS.muted,
    textAlign: "center",
    marginTop: 12,
    marginBottom: 25,
  },

  sectionLabel: {
    fontSize: 10,
    color: COLORS.muted,
    fontWeight: "900",
    letterSpacing: 1.1,
    textAlign: "center",
    marginBottom: 15,
  },

  cameraButton: {
    backgroundColor: COLORS.blue,
    width: "100%",
    borderRadius: 19,
    padding: 14,
    flexDirection: "row",
    alignItems: "center",
    marginBottom: 12,
    borderBottomWidth: 4,
    borderBottomColor: "#2465CE",
  },

  buttonIcon: {
    width: 51,
    height: 51,
    borderRadius: 15,
    backgroundColor: "#FFFFFF26",
    alignItems: "center",
    justifyContent: "center",
  },

  buttonEmoji: {
    fontSize: 27,
  },

  buttonContent: {
    flex: 1,
    paddingHorizontal: 12,
  },

  cameraTitle: {
    fontSize: 16,
    fontWeight: "900",
    color: COLORS.white,
  },

  cameraSubtitle: {
    fontSize: 11,
    color: "#D7E7FF",
    marginTop: 4,
  },

  cameraArrow: {
    fontSize: 23,
    color: COLORS.white,
    fontWeight: "900",
  },

  galleryButton: {
    width: "100%",
    borderRadius: 19,
    padding: 14,
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: "#F1F7FF",
    borderWidth: 2,
    borderColor: COLORS.border,
  },

  galleryIcon: {
    width: 51,
    height: 51,
    borderRadius: 15,
    backgroundColor: "#DCEBFF",
    alignItems: "center",
    justifyContent: "center",
  },

  galleryTitle: {
    fontSize: 16,
    fontWeight: "900",
    color: COLORS.navy,
  },

  gallerySubtitle: {
    fontSize: 11,
    color: COLORS.muted,
    marginTop: 4,
  },

  galleryArrow: {
    fontSize: 23,
    fontWeight: "900",
    color: COLORS.blue,
  },

  tipBox: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: "#FFF7E3",
    borderRadius: 15,
    padding: 14,
    marginTop: 22,
    width: "100%",
    gap: 10,
  },

  tipEmoji: {
    fontSize: 23,
  },

  tipText: {
    flex: 1,
    color: "#92723C",
    fontSize: 12,
    lineHeight: 19,
  },

  tipBold: {
    fontWeight: "900",
  },

  previewBadge: {
    backgroundColor: "#E8F8F3",
    paddingVertical: 8,
    paddingHorizontal: 17,
    borderRadius: 30,
    marginBottom: 18,
  },

  previewBadgeText: {
    color: COLORS.green,
    fontSize: 10,
    fontWeight: "900",
    letterSpacing: 1,
  },

  photoFrame: {
    width: "100%",
    height: 270,
    borderRadius: 22,
    backgroundColor: "#EAF4FF",
    overflow: "hidden",
    borderWidth: 3,
    borderColor: "#D4E7FF",
    position: "relative",
  },

  photo: {
    width: "100%",
    height: "100%",
  },

  photoTag: {
    position: "absolute",
    bottom: 12,
    left: 12,
    backgroundColor: "#17375EDD",
    paddingHorizontal: 13,
    paddingVertical: 8,
    borderRadius: 20,
  },

  photoTagText: {
    color: COLORS.white,
    fontWeight: "900",
    fontSize: 10,
    letterSpacing: 1,
  },

  photoAdvice: {
    flexDirection: "row",
    gap: 10,
    alignItems: "center",
    width: "100%",
    padding: 13,
    borderRadius: 15,
    backgroundColor: "#EFFAF7",
    marginTop: 16,
    marginBottom: 5,
  },

  adviceEmoji: {
    fontSize: 23,
  },

  adviceText: {
    flex: 1,
    color: "#368B78",
    fontSize: 12,
    lineHeight: 19,
    fontWeight: "600",
  },

  primaryButton: {
    width: "100%",
    backgroundColor: COLORS.green,
    paddingVertical: 19,
    borderRadius: 18,
    alignItems: "center",
    marginTop: 17,
    borderBottomWidth: 4,
    borderBottomColor: "#159779",
  },

  primaryButtonText: {
    fontSize: 17,
    fontWeight: "900",
    color: COLORS.white,
  },

  secondaryButton: {
    width: "100%",
    backgroundColor: "#EFF5FD",
    paddingVertical: 17,
    borderRadius: 18,
    alignItems: "center",
    marginTop: 11,
  },

  secondaryButtonText: {
    fontSize: 15,
    fontWeight: "800",
    color: COLORS.navy,
  },

  backButton: {
    paddingVertical: 16,
    alignItems: "center",
  },

  backText: {
    fontSize: 12,
    color: COLORS.muted,
    fontWeight: "700",
  },

  successCircle: {
    width: 104,
    height: 104,
    borderRadius: 52,
    backgroundColor: "#E8F8F3",
    alignItems: "center",
    justifyContent: "center",
    marginBottom: 18,
  },

  successEmoji: {
    fontSize: 53,
  },

  readyPhotoWrapper: {
    width: 148,
    height: 148,
    marginBottom: 17,
    position: "relative",
  },

  readyPhoto: {
    width: 148,
    height: 148,
    borderRadius: 74,
    borderWidth: 5,
    borderColor: "#D4F4E9",
  },

  checkBadge: {
    position: "absolute",
    bottom: 3,
    right: 3,
    backgroundColor: COLORS.green,
    width: 37,
    height: 37,
    borderRadius: 19,
    alignItems: "center",
    justifyContent: "center",
    borderWidth: 3,
    borderColor: COLORS.white,
  },

  checkBadgeText: {
    fontSize: 20,
    color: COLORS.white,
    fontWeight: "900",
  },

  readyStatus: {
    flexDirection: "row",
    backgroundColor: "#EAF9F4",
    borderRadius: 25,
    paddingHorizontal: 16,
    paddingVertical: 10,
    alignItems: "center",
    gap: 8,
    marginBottom: 24,
  },

  greenDot: {
    width: 8,
    height: 8,
    backgroundColor: COLORS.green,
    borderRadius: 4,
  },

  readyStatusText: {
    color: "#168C70",
    fontWeight: "900",
    fontSize: 11,
    letterSpacing: 1,
  },

  gameInfo: {
    flexDirection: "row",
    backgroundColor: "#F0F6FF",
    borderRadius: 18,
    padding: 18,
    width: "100%",
    gap: 12,
    alignItems: "center",
  },

  gameInfoEmoji: {
    fontSize: 32,
  },

  gameInfoContent: {
    flex: 1,
  },

  gameInfoTitle: {
    fontSize: 15,
    fontWeight: "900",
    color: COLORS.navy,
  },

  gameInfoText: {
    fontSize: 12,
    lineHeight: 19,
    color: COLORS.muted,
    marginTop: 5,
  },

  startButton: {
    backgroundColor: COLORS.yellow,
    width: "100%",
    borderRadius: 19,
    paddingVertical: 20,
    alignItems: "center",
    marginTop: 23,
    borderBottomWidth: 5,
    borderBottomColor: "#E6A92B",
  },

  startButtonText: {
    color: "#62430E",
    fontWeight: "900",
    fontSize: 19,
    letterSpacing: 0.5,
  },

  disabledButton: {
    opacity: 0.6,
  },

  footerArea: {
    alignItems: "center",
    marginTop: 30,
  },

  footerEmoji: {
    fontSize: 25,
    letterSpacing: 8,
  },

  footerSlogan: {
    fontSize: 13,
    color: "#6482A1",
    fontWeight: "700",
    textAlign: "center",
    marginTop: 13,
  },

  footer: {
    marginTop: 25,
    fontSize: 9,
    letterSpacing: 2,
    fontWeight: "900",
    color: "#9BB4CC",
  },
});
