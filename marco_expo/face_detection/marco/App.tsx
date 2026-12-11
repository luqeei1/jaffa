
import React, { useState } from "react";
import {
  View,
  Text,
  Image,
  Pressable,
  ScrollView,
  StyleSheet,
  SafeAreaView,
  ActivityIndicator,
  Alert,
  StatusBar as NativeStatusBar,
} from "react-native";
import * as ImagePicker from "expo-image-picker";
import { File } from "expo-file-system";
import { fetch } from "expo/fetch";
import { StatusBar } from "expo-status-bar";

const API_URL = "http://10.163.204.171:8000";

const colours = {
  paper: "#F5F2E9",
  white: "#FFFEFA",
  ink: "#222722",
  grey: "#6C7067",
  yellow: "#F2C14E",
  green: "#35584D",
  line: "#D8D7CB",
};

type Screen = "choose" | "preview" | "ready";
type PhotoSource = "camera" | "gallery";

function Eyes() {
  return (
    <View style={styles.eyes}>
      {[0, 1].map((eye) => (
        <View key={eye} style={styles.eye}>
          <View style={styles.pupil} />
        </View>
      ))}
    </View>
  );
}

export default function App() {
  const [screen, setScreen] = useState<Screen>("choose");
  const [photo, setPhoto] = useState<string | null>(null);
  const [source, setSource] = useState<PhotoSource>("camera");
  const [uploading, setUploading] = useState(false);

  async function pickPhoto(from: PhotoSource) {
    try {
      if (from === "camera") {
        const permission =
          await ImagePicker.requestCameraPermissionsAsync();

        if (!permission.granted) {
          Alert.alert(
            "Camera access",
            "Please allow camera access to take a photo."
          );
          return;
        }
      }

      const options: ImagePicker.ImagePickerOptions = {
        mediaTypes: ["images"],
        allowsEditing: false,
        quality: 0.9,
      };

      const result =
        from === "camera"
          ? await ImagePicker.launchCameraAsync(options)
          : await ImagePicker.launchImageLibraryAsync(options);

      if (result.canceled || !result.assets.length) return;

      setPhoto(result.assets[0].uri);
      setSource(from);
      setScreen("preview");
    } catch (error) {
      console.error("Photo picker error:", error);
      Alert.alert(
        "Couldn't open photos",
        "Please try again."
      );
    }
  }

  async function submitPhoto() {
    if (!photo || uploading) return;

    setUploading(true);

    try {
      const formData = new FormData();
      formData.append("file", new File(photo));

      const response = await fetch(`${API_URL}/upload-photo`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        throw new Error(
          `Upload failed: ${response.status} ${await response.text()}`
        );
      }

      const data = await response.json();

      if (data.success !== true) {
        throw new Error("Server did not confirm upload");
      }

      setScreen("ready");
    } catch (error) {
      console.error(error);
      Alert.alert(
        "Couldn't send your photo",
        String(error)
      );
    } finally {
      setUploading(false);
    }
  }

  function reset() {
    setPhoto(null);
    setScreen("choose");
  }

  const number =
    screen === "choose" ? "01" :
    screen === "preview" ? "02" : "03";

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar style="dark" />

      <ScrollView
        contentContainerStyle={styles.page}
        showsVerticalScrollIndicator={false}
      >
        <View style={styles.topBar}>
          <View style={styles.brand}>
            <Eyes />
            <Text style={styles.brandText}>marco</Text>
            <Text style={styles.brandDot}>.</Text>
          </View>

          <Text style={styles.pageNumber}>{number} / 03</Text>
        </View>

        <View style={styles.rule} />

        {screen === "choose" && (
          <View style={styles.main}>
            <View style={styles.intro}>
              <Text style={styles.smallHeading}>
                BEFORE THE GAME
              </Text>

              <Text style={styles.heading}>
                Who am I{"\n"}looking for?
              </Text>

              <Text style={styles.paragraph}>
                Give Marco a photo of yourself before you
                hide. It's how he'll know he's found the
                right person.
              </Text>
            </View>

            <View style={styles.ticket}>
              <View style={styles.ticketTop}>
                <Text style={styles.ticketLabel}>
                  PLAYER PHOTO
                </Text>
                <Text style={styles.ticketNumber}>
                  #001
                </Text>
              </View>

              <View style={styles.ticketCentre}>
                <View style={styles.largeEyes}>
                  <View style={styles.largeEye}>
                    <View style={styles.largePupil} />
                  </View>
                  <View style={styles.largeEye}>
                    <View style={styles.largePupil} />
                  </View>
                </View>
              </View>

              <View style={styles.ticketBottom}>
                <Text style={styles.ticketBottomText}>
                  Marco's watching...
                </Text>
              </View>
            </View>

            <Text style={styles.choiceHeading}>
              Let's get your picture.
            </Text>

            <Pressable
              style={({ pressed }) => [
                styles.mainButton,
                pressed && styles.pressed,
              ]}
              onPress={() => pickPhoto("camera")}
            >
              <View>
                <Text style={styles.mainButtonText}>
                  Take a photo
                </Text>
                <Text style={styles.mainButtonSubtext}>
                  Open your camera
                </Text>
              </View>

              <Text style={styles.mainButtonArrow}>↗</Text>
            </Pressable>

            <Pressable
              style={({ pressed }) => [
                styles.otherButton,
                pressed && styles.pressed,
              ]}
              onPress={() => pickPhoto("gallery")}
            >
              <View>
                <Text style={styles.otherButtonText}>
                  Choose a photo
                </Text>
                <Text style={styles.otherButtonSubtext}>
                  Pick one from your phone
                </Text>
              </View>

              <Text style={styles.otherButtonArrow}>↗</Text>
            </Pressable>

            <View style={styles.tip}>
              <Text style={styles.tipTitle}>A quick tip</Text>
              <Text style={styles.tipBody}>
                Face the camera and find somewhere
                with good lighting. No sunglasses
                or silly disguises just yet.
              </Text>
            </View>
          </View>
        )}

        {screen === "preview" && photo && (
          <View style={styles.main}>
            <Text style={styles.smallHeading}>
              THE PHOTO
            </Text>

            <Text style={styles.heading}>
              Is this you?
            </Text>

            <Text style={styles.paragraph}>
              Have a quick look. Make sure we can see
              your face properly.
            </Text>

            <View style={styles.photoFrame}>
              <Image
                source={{ uri: photo }}
                style={styles.photo}
                resizeMode="contain"
              />
            </View>

            <View style={styles.photoCaption}>
              <Text style={styles.photoCaptionLeft}>
                YOUR PHOTO
              </Text>
              <Text style={styles.photoCaptionRight}>
                NOT SENT YET
              </Text>
            </View>

            <Pressable
              style={({ pressed }) => [
                styles.mainButton,
                styles.confirmButton,
                pressed && styles.pressed,
                uploading && styles.disabled,
              ]}
              onPress={submitPhoto}
              disabled={uploading}
            >
              {uploading ? (
                <View style={styles.loadingRow}>
                  <ActivityIndicator color={colours.ink} />
                  <Text style={styles.mainButtonText}>
                    Sending photo...
                  </Text>
                </View>
              ) : (
                <>
                  <Text style={styles.mainButtonText}>
                    Yep, that's me
                  </Text>
                  <Text style={styles.mainButtonArrow}>↗</Text>
                </>
              )}
            </Pressable>

            <Pressable
              style={({ pressed }) => [
                styles.otherButton,
                pressed && styles.pressed,
              ]}
              onPress={() => pickPhoto(source)}
              disabled={uploading}
            >
              <Text style={styles.otherButtonText}>
                {source === "camera"
                  ? "Take another"
                  : "Choose another"}
              </Text>
              <Text style={styles.otherButtonArrow}>↗</Text>
            </Pressable>

            <Pressable
              style={styles.backLink}
              onPress={reset}
              disabled={uploading}
            >
              <Text style={styles.backText}>
                ← Back
              </Text>
            </Pressable>
          </View>
        )}

        {screen === "ready" && photo && (
          <View style={styles.main}>
            <Text style={styles.smallHeading}>
              READY TO PLAY
            </Text>

            <Text style={styles.heading}>
              Got you.
            </Text>

            <Text style={styles.paragraph}>
              Marco has your photo. Now all you need
              to do is find a good hiding spot.
            </Text>

            <View style={styles.readyCard}>
              <View style={styles.readyTop}>
                <Text style={styles.readyLabel}>
                  PLAYER REGISTERED
                </Text>
                <Text style={styles.readyTick}>✓</Text>
              </View>

              <Image
                source={{ uri: photo }}
                style={styles.readyPhoto}
                resizeMode="cover"
              />

              <Text style={styles.readyCardText}>
                Photo received.
              </Text>

              <Text style={styles.readyCardSubtext}>
                Marco knows who to look for.
              </Text>
            </View>

            <View style={styles.nextSection}>
              <Text style={styles.nextNumber}>01.</Text>
              <View style={styles.nextContent}>
                <Text style={styles.nextTitle}>
                  Find your hiding spot.
                </Text>
                <Text style={styles.nextDescription}>
                  When the game begins, Marco will
                  start searching. Stay hidden!
                </Text>
              </View>
            </View>

            <Pressable
              style={({ pressed }) => [
                styles.otherButton,
                pressed && styles.pressed,
              ]}
              onPress={reset}
            >
              <Text style={styles.otherButtonText}>
                Change my photo
              </Text>
              <Text style={styles.otherButtonArrow}>↗</Text>
            </Pressable>
          </View>
        )}

        <View style={styles.footer}>
          <Text style={styles.footerLeft}>
            MARCO / HIDE & SEEK
          </Text>
          <Text style={styles.footerRight}>
            TEAM JAFFA
          </Text>
        </View>
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: colours.paper,
    paddingTop: NativeStatusBar.currentHeight ?? 0,
  },

  page: {
    flexGrow: 1,
    paddingHorizontal: 24,
    paddingTop: 18,
    paddingBottom: 26,
  },

  topBar: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
  },

  brand: {
    flexDirection: "row",
    alignItems: "center",
  },

  brandText: {
    fontSize: 31,
    fontWeight: "900",
    letterSpacing: -1.8,
    color: colours.ink,
    marginLeft: 11,
  },

  brandDot: {
    fontSize: 31,
    fontWeight: "900",
    color: "#CE6748",
  },

  eyes: {
    flexDirection: "row",
    gap: 3,
    alignItems: "center",
  },

  eye: {
    width: 13,
    height: 19,
    borderRadius: 9,
    backgroundColor: colours.ink,
    justifyContent: "center",
    alignItems: "center",
  },

  pupil: {
    width: 4,
    height: 4,
    borderRadius: 2,
    backgroundColor: colours.white,
    marginLeft: 3,
  },

  pageNumber: {
    fontSize: 12,
    fontWeight: "700",
    letterSpacing: 1,
    color: colours.grey,
  },

  rule: {
    height: 2,
    backgroundColor: colours.ink,
    marginTop: 16,
    marginBottom: 32,
  },

  main: {
    flex: 1,
  },

  intro: {
    marginBottom: 25,
  },

  smallHeading: {
    fontSize: 11,
    fontWeight: "800",
    letterSpacing: 2,
    color: "#A14E39",
    marginBottom: 14,
  },

  heading: {
    fontSize: 42,
    lineHeight: 46,
    fontWeight: "900",
    letterSpacing: -1.8,
    color: colours.ink,
  },

  paragraph: {
    fontSize: 15,
    lineHeight: 23,
    color: colours.grey,
    marginTop: 14,
    marginBottom: 25,
    maxWidth: 325,
  },

  ticket: {
    height: 188,
    backgroundColor: colours.green,
    borderRadius: 8,
    overflow: "hidden",
    marginBottom: 28,
  },

  ticketTop: {
    flexDirection: "row",
    justifyContent: "space-between",
    paddingHorizontal: 17,
    paddingTop: 15,
  },

  ticketLabel: {
    color: "#D5E2D7",
    fontSize: 10,
    letterSpacing: 1.8,
    fontWeight: "700",
  },

  ticketNumber: {
    color: "#D5E2D7",
    fontSize: 10,
    fontWeight: "700",
  },

  ticketCentre: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
  },

  largeEyes: {
    flexDirection: "row",
    gap: 11,
    transform: [{ rotate: "-7deg" }],
  },

  largeEye: {
    backgroundColor: colours.paper,
    width: 44,
    height: 58,
    borderRadius: 25,
    alignItems: "center",
    justifyContent: "center",
  },

  largePupil: {
    width: 17,
    height: 23,
    borderRadius: 12,
    backgroundColor: colours.ink,
    marginLeft: 8,
  },

  ticketBottom: {
    borderTopWidth: 1,
    borderTopColor: "#59786D",
    paddingVertical: 11,
    alignItems: "center",
  },

  ticketBottomText: {
    color: "#E0E7DD",
    fontSize: 12,
    fontWeight: "600",
  },

  choiceHeading: {
    fontSize: 18,
    fontWeight: "800",
    color: colours.ink,
    marginBottom: 15,
  },

  mainButton: {
    minHeight: 74,
    backgroundColor: colours.yellow,
    borderRadius: 8,
    paddingHorizontal: 20,
    paddingVertical: 17,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    marginBottom: 11,
  },

  mainButtonText: {
    fontSize: 17,
    color: colours.ink,
    fontWeight: "800",
  },

  mainButtonSubtext: {
    color: "#685626",
    fontSize: 12,
    marginTop: 5,
  },

  mainButtonArrow: {
    fontSize: 25,
    color: colours.ink,
    fontWeight: "600",
  },

  otherButton: {
    minHeight: 74,
    backgroundColor: colours.white,
    borderWidth: 1,
    borderColor: colours.line,
    borderRadius: 8,
    paddingHorizontal: 20,
    paddingVertical: 17,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    marginBottom: 10,
  },

  otherButtonText: {
    color: colours.ink,
    fontSize: 16,
    fontWeight: "750",
  },

  otherButtonSubtext: {
    color: colours.grey,
    fontSize: 12,
    marginTop: 5,
  },

  otherButtonArrow: {
    color: colours.ink,
    fontSize: 23,
  },

  pressed: {
    opacity: 0.75,
  },

  disabled: {
    opacity: 0.6,
  },

  tip: {
    marginTop: 25,
    paddingTop: 17,
    borderTopWidth: 1,
    borderTopColor: colours.line,
  },

  tipTitle: {
    color: colours.ink,
    fontSize: 13,
    fontWeight: "800",
    marginBottom: 5,
  },

  tipBody: {
    color: colours.grey,
    fontSize: 13,
    lineHeight: 20,
  },

  photoFrame: {
    width: "100%",
    height: 330,
    backgroundColor: "#E4E3D9",
    borderRadius: 8,
    overflow: "hidden",
    borderWidth: 1,
    borderColor: colours.line,
  },

  photo: {
    width: "100%",
    height: "100%",
  },

  photoCaption: {
    flexDirection: "row",
    justifyContent: "space-between",
    marginTop: 10,
    marginBottom: 28,
  },

  photoCaptionLeft: {
    fontSize: 10,
    fontWeight: "700",
    letterSpacing: 1,
    color: colours.ink,
  },

  photoCaptionRight: {
    fontSize: 10,
    fontWeight: "700",
    letterSpacing: 1,
    color: colours.grey,
  },

  confirmButton: {
    marginBottom: 11,
  },

  loadingRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 12,
  },

  backLink: {
    alignSelf: "center",
    paddingVertical: 17,
  },

  backText: {
    color: colours.grey,
    fontSize: 14,
    fontWeight: "600",
  },

  readyCard: {
    backgroundColor: colours.green,
    borderRadius: 8,
    padding: 20,
    alignItems: "center",
    marginTop: 8,
    marginBottom: 28,
  },

  readyTop: {
    width: "100%",
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: 23,
  },

  readyLabel: {
    fontSize: 10,
    fontWeight: "700",
    letterSpacing: 1.5,
    color: "#D5E2D7",
  },

  readyTick: {
    fontSize: 21,
    color: colours.yellow,
    fontWeight: "800",
  },

  readyPhoto: {
    width: 145,
    height: 145,
    borderRadius: 73,
    borderWidth: 5,
    borderColor: colours.paper,
  },

  readyCardText: {
    color: colours.white,
    fontSize: 23,
    fontWeight: "800",
    marginTop: 21,
  },

  readyCardSubtext: {
    color: "#D5E2D7",
    fontSize: 13,
    marginTop: 7,
    marginBottom: 5,
  },

  nextSection: {
    flexDirection: "row",
    borderTopWidth: 2,
    borderTopColor: colours.ink,
    paddingTop: 21,
    marginBottom: 30,
    gap: 17,
  },

  nextNumber: {
    fontSize: 17,
    fontWeight: "800",
    color: "#A14E39",
  },

  nextContent: {
    flex: 1,
  },

  nextTitle: {
    fontSize: 19,
    fontWeight: "800",
    color: colours.ink,
    marginBottom: 8,
  },

  nextDescription: {
    color: colours.grey,
    fontSize: 14,
    lineHeight: 22,
  },

  footer: {
    marginTop: 45,
    paddingTop: 18,
    borderTopWidth: 1,
    borderTopColor: colours.line,
    flexDirection: "row",
    justifyContent: "space-between",
  },

  footerLeft: {
    fontSize: 10,
    fontWeight: "700",
    color: colours.grey,
    letterSpacing: 0.8,
  },

  footerRight: {
    fontSize: 10,
    fontWeight: "700",
    color: colours.grey,
    letterSpacing: 0.8,
  },
});
